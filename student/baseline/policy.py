"""DQN over the current frame's RGB-D candidates. All tensors stay on the CPU."""
from collections import deque
from copy import deepcopy

import torch
from torch import nn

import api
from baseline.observation import search_features


class QNetwork(nn.Module):
    """Score each candidate using its own features, the whole pile and the robot state."""

    def __init__(self, columns=len(api.CHANNELS)+7):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(columns, 32), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(32 + 32 + 8, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, candidates, mask, robot):
        features = self.encode(candidates[..., :self.encode[0].in_features])
        pile = features.masked_fill(~mask[..., None], 0).amax(dim=1)
        context = torch.cat((pile, robot), dim=-1)
        inputs = torch.cat((features, context[:, None].expand(-1, features.size(1), -1)), dim=-1)
        return self.score(inputs).squeeze(-1)


def state(obs):
    # The camera features used by the DQN are sufficient for replay; full frames are much larger.
    robot = torch.cat((obs["joints"] / torch.pi, obs["gripper"][:, None] / api.GRIPPER_MAX_OPENING,
                       obs["free_places"][:, None] / api.MAX_GREEN), dim=1)
    rows = obs["candidates"]
    valid = obs["pixels"][..., 0] >= 0
    xy = rows[..., :2] * api.POSITION_SCALE
    distances = torch.cdist(xy, xy)
    red = (rows[..., -1] > 0.5) & valid
    near_red = torch.exp(-distances.square() / (2 * 0.055**2)).masked_fill(~red[:, None], 0).amax(2)
    nearby = (distances < 0.045) & valid[:, None]
    height = rows[..., 2]
    overhead = (height[:, None, :] - height[:, :, None]).masked_fill(~nearby, 0).amax(2)
    context = torch.stack((near_red, overhead, nearby.sum(2).clamp(max=12) / 12), dim=2)
    return torch.cat((rows, context, search_features(obs)), dim=2), obs["mask"], robot


class Policy:
    def __init__(self, num_envs=1):
        self.online = QNetwork()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=0.001)
        self.replay = deque(maxlen=8192)
        self.red_replay = deque(maxlen=512)
        self.local_replay = deque(maxlen=1024)
        self.open_replay = deque(maxlen=512)
        self.transitions = 0
        self.updates = 0
        self.loss = 0.0

    @torch.no_grad()
    def act(self, obs, explore=False):
        inputs = state(obs)
        mask = inputs[1]
        scores = self.online(*inputs)
        if explore:
            epsilon = max(0.10, 1.0 - self.transitions / 240)
            random_rows = torch.rand_like(scores)
            rows = inputs[0]
            # Collect real outcomes for rare visible reds and for nearby obstructions.
            # Evaluation always uses the network scores above.
            top, local, exposed, obstructed = rows[..., -4:].unbind(2)
            guide = (3*top + 4*local + 5*exposed - 3*obstructed
                     + rows[..., 2] + 0.25*random_rows)
            clearing = obstructed.bool().any(1, keepdim=True)
            open_target = exposed.bool().any(1, keepdim=True)
            # Long hidden starts yield many more search examples than hand-access examples.
            # Keep exploring the latter until their replay pools contain real actions.
            rare = (clearing & (len(self.local_replay)<48)) | (open_target & (len(self.open_replay)<16))
            explore_rate = torch.where(rare, max(0.9, epsilon), epsilon)
            # Occasionally test a doubtful red grasp, so its outcome can be learned as well.
            probe = clearing & (torch.rand(len(mask),1)<0.12)
            guide = guide + 12*obstructed*probe
            exploratory = torch.where(torch.rand(len(mask), 1) < 0.92, guide, random_rows)
            scores = torch.where(torch.rand(len(mask), 1) < explore_rate, exploratory, scores)
        actions = scores.masked_fill(~mask, -torch.inf).argmax(dim=1)
        return torch.where(mask.any(dim=1), actions, -1)

    def learn(self, obs, actions, rewards, next_obs, done):
        before, after = state(obs), state(next_obs)
        for i, row in enumerate(actions.tolist()):
            if 0 <= row < before[1].size(1) and before[1][i, row]:
                transition = (tuple(value[i].clone() for value in before)
                              + (actions[i].clone(), rewards[i].clone(), done[i].clone())
                              + tuple(value[i].clone() for value in after))
                self.replay.append(transition)
                if obs["candidates"][i, row, 5] > 0.5:
                    self.red_replay.append(transition)
                if before[0][i,:,-1].any():
                    self.local_replay.append(transition)
                elif before[0][i,:,-2].any():
                    self.open_replay.append(transition)
                self.transitions += 1
        if not len(actions) or not self.replay:
            return
        for _ in range(8):
            batch = []
            for pool, limit in ((self.local_replay, 10), (self.open_replay, 5), (self.red_replay, 3)):
                batch.extend(pool[i] for i in torch.randperm(len(pool))[:limit].tolist())
            batch += [self.replay[i] for i in torch.randperm(len(self.replay))[:32-len(batch)].tolist()]
            self._update(batch)

    def _update(self, batch):
        rows, mask, robot, action, reward, terminal, next_rows, next_mask, next_robot = (
            torch.stack(values) for values in zip(*batch))
        predicted = self.online(rows, mask, robot).gather(1, action.long()[:, None]).squeeze(1)
        with torch.no_grad():
            future = self.target(next_rows, next_mask, next_robot).masked_fill(~next_mask, -torch.inf)
            bootstrap = torch.where(terminal | ~next_mask.any(dim=1), 0., future.amax(dim=1))
            expected = reward + 0.95 * bootstrap
        # Delivery is rare and has a much larger return than a failed pinch.
        # Fit the mean Bellman target and clip the resulting gradient before each update.
        loss = nn.functional.mse_loss(predicted, expected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.)
        self.optimizer.step()
        self.loss = loss.item()
        self.updates += 1
        if self.updates % 50 == 0:
            self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        torch.save(dict(online=self.online.state_dict(), target=self.target.state_dict(),
                        optimizer=self.optimizer.state_dict(), updates=self.updates,
                        transitions=self.transitions), path)

    def load(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if "online" not in saved:
            raise ValueError("Expected a trained candidate-DQN checkpoint. Train with the current train.py first.")
        columns = saved["online"]["encode.0.weight"].shape[1]
        extra = self.online.encode[0].in_features - columns
        if extra < 0:
            raise ValueError("This checkpoint requires a newer candidate encoder.")
        if extra:
            # Existing Q values are preserved; resumed training can learn the new image features.
            for network in ("online", "target"):
                old = saved[network]["encode.0.weight"]
                saved[network]["encode.0.weight"] = nn.functional.pad(old, (0, extra))
        self.online.load_state_dict(saved["online"])
        self.target.load_state_dict(saved["target"])
        self.optimizer.load_state_dict(saved["optimizer"])
        if extra:
            moments = self.optimizer.state[self.online.encode[0].weight]
            for key, value in moments.items():
                if torch.is_tensor(value) and value.shape == (self.online.encode[0].out_features, columns):
                    moments[key] = nn.functional.pad(value, (0, extra))
        self.updates, self.transitions = saved["updates"], saved["transitions"]
