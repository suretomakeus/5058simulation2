"""Compact Double-DQN (~5.4k params) over 15 RGB-D features with pocket-digging memory.

Evaluation (explore=False) strictly returns the masked argmax of self.online(*inputs).
"""
from collections import deque
from copy import deepcopy

import torch
from torch import nn

import api
import my_features


class QNetwork(nn.Module):
    """Sample-efficient candidate scorer (~5.4k params) matching our 120-round CPU budget."""

    def __init__(self, in_features=my_features.NUM_CHANNELS, robot_dim=my_features.ROBOT_DIM):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(in_features, 32), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(32 + 32 + robot_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, candidates, mask, robot):
        h = self.encode(candidates[..., :self.encode[0].in_features])
        pile = h.masked_fill(~mask[..., None], 0.0).amax(dim=1)
        ctx = torch.cat((pile, robot), dim=-1)
        inp = torch.cat((h, ctx[:, None, :].expand(-1, h.size(1), -1)), dim=-1)
        return self.score(inp).squeeze(-1)


class Policy:
    def __init__(self, num_envs=1):
        self.online = QNetwork()
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=1e-3)

        self.replay = deque(maxlen=8192)
        self.local_replay = deque(maxlen=1024)
        self.open_replay = deque(maxlen=512)
        self.red_replay = deque(maxlen=512)
        self.lid_replay = deque(maxlen=512)

        self.transitions = 0
        self.updates = 0
        self.loss = 0.0
        self.gamma = 0.90
        self.batch_size = 32

        self._init_memory(num_envs)
        self._last_cache = None

    def _init_memory(self, n):
        home = torch.tensor(my_features.HOME_XY, dtype=torch.float32)
        self.arm_xy = home.repeat(n, 1)
        self.dig_xy = torch.zeros(n, 2)
        self.dig_valid = torch.zeros(n, dtype=torch.bool)
        self.cleared_pockets = [[] for _ in range(n)]
        self.prev_free_places = torch.full((n,), -1, dtype=torch.long)
        self.prev_pick_xy = torch.zeros(n, 2)
        self.prev_pick_valid = torch.zeros(n, dtype=torch.bool)
        self.prev_pick_was_lid = torch.zeros(n, dtype=torch.bool)
        self.prev_pick_height = torch.zeros(n)

    def _ensure_size(self, n):
        if len(self.dig_valid) != n:
            self._init_memory(n)

    def reset(self, done_mask):
        mask = torch.as_tensor(done_mask, dtype=torch.bool).cpu()
        self._ensure_size(len(mask))
        home = torch.tensor(my_features.HOME_XY, dtype=torch.float32)
        for w in mask.nonzero().flatten().tolist():
            self.arm_xy[w] = home
            self.dig_xy[w] = 0.0
            self.dig_valid[w] = False
            self.cleared_pockets[w] = []
            self.prev_free_places[w] = -1
            self.prev_pick_xy[w] = 0.0
            self.prev_pick_valid[w] = False
            self.prev_pick_was_lid[w] = False
            self.prev_pick_height[w] = 0.0

    @staticmethod
    def _has_active_pocket_target(obs_cand_w, obs_mask_w, dig_xy_w):
        xy_w = obs_cand_w[:, :2] * api.POSITION_SCALE + torch.tensor(api.MOUND_CENTRE, dtype=obs_cand_w.dtype)
        z_w = obs_cand_w[:, 2] * api.HEIGHT_SCALE
        is_green = obs_mask_w & (obs_cand_w[:, 5] <= 0.5)
        near = is_green & ((xy_w - dig_xy_w[None, :]).norm(dim=-1) <= 0.050) & (z_w >= 0.072)
        return bool(near.any())

    def _sync_memory(self, obs):
        n = len(obs["mask"])
        self._ensure_size(n)
        free = obs["free_places"].detach().cpu()
        placed = (api.MAX_GREEN - free).clamp(0, api.MAX_GREEN)
        home = torch.tensor(my_features.HOME_XY, dtype=torch.float32)
        for w in range(n):
            pf = int(self.prev_free_places[w])
            cf = int(free[w])
            p_w = int(placed[w])
            if pf < 0:
                self.arm_xy[w] = home if p_w == 0 else api.PLACE_SLOTS[min(p_w - 1, api.MAX_GREEN - 1)]
                continue
            if cf < pf:
                self.arm_xy[w] = api.PLACE_SLOTS[min(max(p_w - 1, 0), api.MAX_GREEN - 1)]
                if bool(self.prev_pick_valid[w]):
                    if bool(self.prev_pick_was_lid[w]):
                        self.cleared_pockets[w].append(self.prev_pick_xy[w].tolist())
                        self.dig_valid[w] = False
                    elif float(self.prev_pick_height[w]) >= 0.100:
                        self.dig_xy[w] = self.prev_pick_xy[w].clone()
                        self.dig_valid[w] = True
            else:
                self.arm_xy[w] = home

            if bool(self.dig_valid[w]) and not self._has_active_pocket_target(
                obs["candidates"][w], obs["mask"][w], self.dig_xy[w]
            ):
                self.cleared_pockets[w].append(self.dig_xy[w].tolist())
                self.dig_valid[w] = False

    def _simulate_next_memory(self, w, next_free, next_cand_w, next_mask_w, pick_xy, pick_valid, was_lid, pick_height):
        pf = int(self.prev_free_places[w])
        cf = int(next_free)
        p_w = int(max(0, min(api.MAX_GREEN, api.MAX_GREEN - cf)))
        home = torch.tensor(my_features.HOME_XY, dtype=torch.float32)
        dig_xy = self.dig_xy[w].clone()
        dig_valid = bool(self.dig_valid[w])
        cleared = list(self.cleared_pockets[w])
        if pf >= 0 and cf < pf:
            arm_xy = api.PLACE_SLOTS[min(max(p_w - 1, 0), api.MAX_GREEN - 1)].clone()
            if pick_valid:
                if was_lid:
                    cleared.append(pick_xy.tolist())
                    dig_valid = False
                elif float(pick_height) >= 0.100:
                    dig_xy = pick_xy.clone()
                    dig_valid = True
        else:
            arm_xy = home

        if dig_valid and not self._has_active_pocket_target(next_cand_w, next_mask_w, dig_xy):
            cleared.append(dig_xy.tolist())
            dig_valid = False
        return arm_xy, dig_xy, dig_valid, cleared

    @torch.no_grad()
    def act(self, obs, explore=False):
        self._sync_memory(obs)
        rows, mask, robot, aux = my_features.build_features(
            obs,
            arm_xy=self.arm_xy,
            dig_xy=self.dig_xy,
            dig_valid=self.dig_valid,
            cleared_pockets=self.cleared_pockets,
        )
        scores = self.online(rows, mask, robot)
        if explore:
            eps = max(0.08, 1.0 - self.transitions / 240.0)
            rand_s = torch.rand_like(scores)
            f_clear_self = rows[..., 7]
            f_search = rows[..., 8]
            f_clear = rows[..., 9]
            f_exp_red = rows[..., 10]
            f_obs_red = rows[..., 11]
            f_trip = rows[..., 12]
            f_off = rows[..., 14]

            guide = (
                8.0 * f_exp_red
                + 6.0 * f_search
                + 6.0 * f_clear
                + 0.8 * f_clear_self
                - 4.5 * f_obs_red
                - 2.5 * f_off
                - 1.0 * f_trip
                + 0.15 * rand_s
            )
            has_clear = (f_obs_red > 0.5).any(dim=1, keepdim=True)
            has_open = (f_exp_red > 0.5).any(dim=1, keepdim=True)
            has_lid = (rows[..., 13] > 0.5).any(dim=1, keepdim=True)
            rare = (
                (has_clear & (len(self.local_replay) < 48))
                | (has_open & (len(self.open_replay) < 16))
                | (has_lid & (len(self.lid_replay) < 20))
            )
            explore_rate = torch.where(rare, max(0.90, eps), eps)
            probe = has_clear & (torch.rand(len(mask), 1) < 0.10)
            can_far = (obs["free_places"].detach().cpu()[:, None] >= 8) & (f_off > 0.5).any(dim=1, keepdim=True)
            far_probe = has_clear & ~probe & can_far & (torch.rand(len(mask), 1) < 0.08)
            guide = guide + 12.0 * f_obs_red * probe + 12.0 * f_off * rand_s * far_probe
            exploratory = torch.where(torch.rand(len(mask), 1) < 0.90, guide, rand_s)
            scores = torch.where(torch.rand(len(mask), 1) < explore_rate, exploratory, scores)

        actions = scores.masked_fill(~mask, -torch.inf).argmax(dim=1)
        actions = torch.where(mask.any(dim=1), actions, -1)

        self._last_cache = (
            obs["candidates"].detach().clone(),
            rows.detach().clone(),
            mask.detach().clone(),
            robot.detach().clone(),
            aux["exposed_lid"].detach().clone(),
            aux["xy_base"].detach().clone(),
            aux["height"].detach().clone(),
        )
        n = len(mask)
        free = obs["free_places"].detach().cpu()
        for w in range(n):
            self.prev_free_places[w] = free[w]
            a = int(actions[w])
            if 0 <= a < mask.size(1) and bool(mask[w, a]):
                self.prev_pick_valid[w] = True
                self.prev_pick_xy[w] = aux["xy_base"][w, a].detach().cpu()
                self.prev_pick_was_lid[w] = bool(aux["exposed_lid"][w, a])
                self.prev_pick_height[w] = float(aux["height"][w, a])
            else:
                self.prev_pick_valid[w] = False
                self.prev_pick_was_lid[w] = False
                self.prev_pick_height[w] = 0.0
        return actions

    def _match_worlds(self, obs_cand):
        if self._last_cache is None:
            return None
        cached_cand = self._last_cache[0]
        m_sub, n_all = obs_cand.size(0), cached_cand.size(0)
        if m_sub == n_all and torch.equal(obs_cand, cached_cand):
            return list(range(n_all))
        used = set()
        idxs = []
        for k in range(m_sub):
            found = None
            for w in range(n_all):
                if w not in used and torch.equal(obs_cand[k], cached_cand[w]):
                    found = w
                    used.add(w)
                    break
            if found is None:
                return None
            idxs.append(found)
        return idxs

    def learn(self, obs, actions, rewards, next_obs, done):
        m_sub = len(actions)
        if m_sub == 0:
            return
        matched = self._match_worlds(obs["candidates"].detach())
        if matched is not None:
            _, c_rows, c_mask, c_robot, c_lid, c_xy, c_h = self._last_cache
            before = (c_rows[matched], c_mask[matched], c_robot[matched])
            next_arms, next_digs, next_dig_val, next_cleared = [], [], [], []
            for k, w in enumerate(matched):
                a = int(actions[k])
                ok = 0 <= a < c_mask.size(1) and bool(c_mask[w, a])
                pxy = c_xy[w, a] if ok else torch.zeros(2)
                wlid = bool(c_lid[w, a]) if ok else False
                ph = float(c_h[w, a]) if ok else 0.0
                arm_w, dig_w, dv_w, clr_w = self._simulate_next_memory(
                    w, next_obs["free_places"][k], next_obs["candidates"][k], next_obs["mask"][k], pxy, ok, wlid, ph
                )
                next_arms.append(arm_w)
                next_digs.append(dig_w)
                next_dig_val.append(dv_w)
                next_cleared.append(clr_w)
            after_rows, after_mask, after_robot, _ = my_features.build_features(
                next_obs,
                arm_xy=torch.stack(next_arms),
                dig_xy=torch.stack(next_digs),
                dig_valid=torch.tensor(next_dig_val, dtype=torch.bool),
                cleared_pockets=next_cleared,
            )
            after = (after_rows, after_mask, after_robot)
        else:
            b_r, b_m, b_rob, _ = my_features.build_features(obs)
            a_r, a_m, a_rob, _ = my_features.build_features(next_obs)
            before = (b_r, b_m, b_rob)
            after = (a_r, a_m, a_rob)

        for i, row in enumerate(actions.tolist()):
            if 0 <= row < before[1].size(1) and bool(before[1][i, row]):
                tr = (
                    tuple(v[i].clone() for v in before)
                    + (actions[i].clone(), rewards[i].float().clone(), done[i].bool().clone())
                    + tuple(v[i].clone() for v in after)
                )
                self.replay.append(tr)
                if obs["candidates"][i, row, 5] > 0.5:
                    self.red_replay.append(tr)
                if (before[0][i, :, 13] > 0.5).any():
                    self.lid_replay.append(tr)
                if (before[0][i, :, 11] > 0.5).any():
                    self.local_replay.append(tr)
                elif (before[0][i, :, 10] > 0.5).any():
                    self.open_replay.append(tr)
                self.transitions += 1

        if not self.replay:
            return
        for _ in range(8):
            batch = []
            for pool, limit in (
                (self.local_replay, 10),
                (self.open_replay, 5),
                (self.red_replay, 3),
                (self.lid_replay, 4),
            ):
                if pool:
                    take = min(limit, len(pool))
                    batch.extend(pool[i] for i in torch.randperm(len(pool))[:take].tolist())
            need = max(0, self.batch_size - len(batch))
            if need:
                take = min(need, len(self.replay))
                batch.extend(self.replay[i] for i in torch.randperm(len(self.replay))[:take].tolist())
            self._update(batch)

    def _update(self, batch):
        rows, mask, robot, action, reward, terminal, next_rows, next_mask, next_robot = (
            torch.stack(values) for values in zip(*batch)
        )
        predicted = self.online(rows, mask, robot).gather(1, action.long()[:, None]).squeeze(1)
        with torch.no_grad():
            next_online = self.online(next_rows, next_mask, next_robot).masked_fill(~next_mask, -torch.inf)
            best_next = next_online.argmax(dim=1, keepdim=True)
            next_target = self.target(next_rows, next_mask, next_robot).gather(1, best_next).squeeze(1)
            bootstrap = torch.where(terminal | ~next_mask.any(dim=1), torch.zeros_like(next_target), next_target)
            expected = reward + self.gamma * bootstrap

        loss = nn.functional.smooth_l1_loss(predicted, expected, beta=5.0)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.loss = float(loss.item())
        self.updates += 1
        if self.updates % 50 == 0:
            self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        torch.save(
            dict(
                online=self.online.state_dict(),
                target=self.target.state_dict(),
                optimizer=self.optimizer.state_dict(),
                updates=self.updates,
                transitions=self.transitions,
            ),
            path,
        )

    def load(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.online.load_state_dict(saved["online"])
        self.target.load_state_dict(saved["target"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.updates = saved["updates"]
        self.transitions = saved["transitions"]
