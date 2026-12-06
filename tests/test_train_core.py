from collections import Counter
from dataclasses import replace
from itertools import islice
import json
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

from src.game.environment import GameConfig, PappluEnv, discard_action
from src.model.encoding import SCHEMA
from src.model.spec import ModelSpec

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from src.evaluation.arena import Deal, HeadToHead, TransformerPolicy, run_matches
    from src.model.network import GameTransformer, load_checkpoint, save_checkpoint
    from src.training.train import CollectPlan, Learner, TrainConfig, Trajectories, Trainer, _Buffer, collect


RUN_ID = str(UUID(int=93))
TINY = ModelSpec(width=16, layers=1, heads=2, ffn=32)


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestTrainingCore(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.game = GameConfig(max_turns=1)

    def test_columnar_roundtrip_rejects_incompatible_and_corrupt_rollouts(self):
        network = GameTransformer(TINY, SCHEMA)
        policy = TransformerPolicy(network, self.game, sample=True, record=True)
        results = list(run_matches((Deal(9, (0,)), Deal(11, (0, 0))), (policy,), self.game))
        batch = Trajectories.from_results(results, 4, RUN_ID)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "batch-001.pt"
            batch.save(path)
            loaded = Trajectories.load(path)
            self.assertEqual((loaded.version, loaded.episodes, loaded.decisions), (4, 2, 6))
            self.assertEqual(loaded.suffix.shape, (6, 30, 8))
            for name in ("prefix", "suffix", "decision_end", "cut", "action", "behavior_logp", "utility", "legal",
                         "behavior_value"):
                torch.testing.assert_close(getattr(batch, name), getattr(loaded, name))
            saved = torch.load(path, weights_only=True)
            torch.save({**saved, "format": 6}, path)
            with self.assertRaisesRegex(ValueError, "incompatible rollout batch format"):
                Trajectories.load(path)
            torch.save({**saved, "schema": {**saved["schema"], "version": 6}}, path)
            with self.assertRaisesRegex(ValueError, "incompatible rollout token schema"):
                Trajectories.load(path)
            for changes, text in (
                ({"cut": batch.cut + 1}, "prefix cuts"),
                ({"decision_end": batch.decision_end + 1}, "offsets"),
                ({"behavior_logp": torch.full_like(batch.behavior_logp, float("nan"))}, "behavior"),
                ({"behavior_value": torch.full_like(batch.behavior_value, float("inf"))}, "behavior values"),
                ({"behavior_value": batch.behavior_value[:-1]}, "decision column lengths"),
            ):
                with self.subTest(text=text):
                    replace(batch, **changes).save(path)
                    with self.assertRaisesRegex(ValueError, text):
                        Trajectories.load(path)
            replace(batch, action=torch.full_like(batch.action, 54)).save(path)
            with self.assertRaisesRegex(ValueError, "legal action"):
                Trajectories.load(path)
            suffix = batch.suffix.clone()
            suffix[0, -1, 7] = 55
            replace(batch, suffix=suffix).save(path)
            with self.assertRaisesRegex(ValueError, "pointer outside the action space"):
                Trajectories.load(path)

    def test_neural_declaration_reward_survives_rollout_and_replay(self):
        model = GameTransformer(TINY, SCHEMA)
        env = PappluEnv(self.game)
        obs = env.reset_warm_start(9)
        for face, count in enumerate(obs.hand):
            if count:
                env.reset_warm_start(9)
                action = discard_action(face)
                if env.step(action).won:
                    break
        else:
            self.fail("warm-start fixture has no winning discard")
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.policy.bias[action] = 100
            model.value.weight.zero_()
            model.value.bias.fill_(0.375)
        policy = TransformerPolicy(model, self.game, record=True)
        runs = list(run_matches((Deal(9, (0,), curriculum=0),), (policy,), self.game))
        self.assertEqual((runs[0].winner, runs[0].action_count), (0, 1))
        batch = Trajectories.from_results(runs, 0, RUN_ID)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "batch-win.pt"
            batch.save(path)
            batch = Trajectories.load(path)
        self.assertEqual(batch.action.tolist(), [action])
        self.assertEqual(batch.behavior_value.tolist(), [0.375])
        buffer = _Buffer(4, 3)
        self.assertTrue(buffer.add(batch, 0))
        sample = buffer.sample(Random(55), 1, 0)
        self.assertEqual(sample.reward.tolist(), [[1.0]])

    def test_collection_cycles_cold_deals_with_the_online_policy_in_every_seat(self):
        plan = CollectPlan(player_counts=(4, 1, 2))
        rng = Random("cold-deals")
        self.assertEqual(
            list(islice(plan.deals("cold-deals"), 6)),
            [Deal(rng.getrandbits(63), (0,) * players) for players in (4, 1, 2, 4, 1, 2)],
        )

    def test_buffer_preserves_terminal_reward_and_rejects_future_or_stale_batches(self):
        model = GameTransformer(TINY, SCHEMA)
        policy = TransformerPolicy(model, self.game, sample=True, record=True)
        runs = list(run_matches([Deal(11, (0,))], [policy], self.game))
        batch = Trajectories.from_results(runs, 7, RUN_ID)
        buffer = _Buffer(4, 3)
        self.assertFalse(buffer.add(batch, 6))
        self.assertTrue(buffer.add(batch, 10))
        sample = buffer.sample(Random(55), 1, 10)
        self.assertEqual(sample.valid.tolist(), [[True, True]])
        torch.testing.assert_close(sample.discount, torch.tensor([[0.995, 0.0]]))
        self.assertEqual(sample.tokens.cut.tolist(), [[30, 31]])
        torch.testing.assert_close(sample.reward, torch.tensor([[0.0, runs[0].outcome.utilities()[0]]]))
        torch.testing.assert_close(sample.behavior_logp[0], batch.behavior_logp)
        buffer.prune(11)
        self.assertEqual(len(buffer), 0)
        self.assertFalse(buffer.add(batch, 11))

    def test_inbox_loads_newest_batches_and_drops_the_oldest_excess(self):
        with TemporaryDirectory() as directory:
            trainer = Trainer.open(Path(directory), {
                "game": self.game.to_dict(), "actors": 1, "torch_threads": 1,
            }, spec=TINY)
            policy = TransformerPolicy(trainer.learner.online, self.game, record=True)
            results = list(run_matches((Deal(9, (0,), curriculum=0),), (policy,), self.game))
            trainer.learner.version = 18
            for version in range(19):
                path = trainer.inbox / f"batch-{version}.pt"
                Trajectories.from_results(results, version, trainer.run_id).save(path)
                os.utime(path, (version + 1, version + 1))
            trainer._ingest()
            self.assertEqual([chunk.version for chunk in trainer.buffer.chunks], list(range(18, 10, -1)))
            self.assertEqual({path.name for path in trainer.inbox.iterdir()},
                             {f"batch-{version}.pt" for version in range(3, 11)})
            self.assertEqual(trainer.dropped_batches, 3)

    def test_buckets_keep_short_trajectories_separate_and_only_pad_after_terminal(self):
        lengths = (1, 8, 120)
        decisions = sum(lengths)
        batch = Trajectories(
            0, 3, RUN_ID, torch.ones(3, dtype=torch.uint8), torch.tensor([1.0, 0.5, -1.0]),
            torch.ones(decisions, SCHEMA.fields, dtype=torch.uint8), torch.tensor(lengths).cumsum(0),
            torch.ones(decisions, SCHEMA.suffix_tokens, SCHEMA.fields, dtype=torch.uint8),
            torch.tensor(lengths).cumsum(0), torch.cat([torch.arange(1, n + 1) for n in lengths]),
            torch.full((decisions,), 2), torch.ones(decisions, dtype=torch.uint8), torch.zeros(decisions),
            torch.zeros(decisions),
        )
        buffer = _Buffer(decisions, 3)
        self.assertTrue(buffer.add(batch, 0))
        rng = Random(21)
        observed = set()
        for _ in range(12):
            sample = buffer.sample(rng, 4, 0)
            seen = set(sample.valid.sum(dim=1).tolist())
            self.assertTrue(seen <= {1, 8} or seen == {120}, seen)
            observed.update(seen)
            self.assertEqual(sample.action.size(1), max(seen))
            for index, valid in enumerate(sample.valid):
                length = int(valid.sum())
                torch.testing.assert_close(sample.tokens.cut[index, :length], torch.arange(1, length + 1))
                torch.testing.assert_close(sample.discount[index, :length - 1], torch.full((length - 1,), .995))
                self.assertFalse(sample.discount[index, length - 1:].any())
                self.assertEqual(sample.reward[index].nonzero().flatten().tolist(), [length - 1])
                self.assertEqual(sample.reward[index, length - 1].item(), {1: 1.0, 8: 0.5, 120: -1.0}[length])
        self.assertEqual(observed, set(lengths))

        frequencies = Counter(int(buffer.sample(rng, 1, 0).valid.sum()) for _ in range(900))
        for length in lengths:
            self.assertGreater(frequencies[length], 240, frequencies)
            self.assertLess(frequencies[length], 360, frequencies)

        peer = _Buffer(decisions * 2, 20)
        peer.add(batch, 0)
        peer.add(replace(batch, players=torch.tensor([2, 2, 1], dtype=torch.uint8)), 0)
        shared = {(1, 0): 2, (1, 14): 1}
        observed_buckets = set()
        for version in range(4):
            left = buffer.sample(Random(55), 4, version, seed=41, targets=shared)
            right = peer.sample(Random(73), 4, version, seed=41, targets=shared)
            self.assertEqual(left.valid.size(1) > 8, right.valid.size(1) > 8)
            observed_buckets.add(left.valid.size(1) > 8)
        self.assertEqual(observed_buckets, {False, True})

        fallback = peer.sample(Random(55), 4, 4, seed=41, targets={(2, 14): 1})
        self.assertLessEqual(fallback.valid.size(1), 8)

        recent = _Buffer(decisions * 2, 100)
        recent.add(batch, 50)
        recent.add(replace(batch, version=50, utility=-batch.utility), 50)
        sample = recent.sample(Random(55), 200, 50, targets={(1, 14): 1})
        fresh = int((sample.reward[:, -1] == 1).sum())
        self.assertGreater(fresh, 180)
        self.assertLess(fresh, 200)

    def test_published_revision_does_not_change_live_stream_actions(self):
        plan = CollectPlan(player_counts=(1, 2), batch_decisions=1, uniform_mix=0)
        old, new = (GameTransformer(TINY, SCHEMA) for _ in range(2))
        for action, network in enumerate((old, new)):
            with torch.no_grad():
                for param in network.parameters():
                    param.zero_()
                network.policy.bias[action] = 100
        emitted = []
        persist = Trajectories.save
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "latest-model.pt"

            def publish(network, version):
                save_checkpoint(path, network, self.game.to_dict(), {
                    "version": version, "run_id": RUN_ID, "plan": plan.to_dict(),
                })

            def on_save(batch, destination):
                persist(batch, destination)
                emitted.append(Trajectories.load(destination))
                if len(emitted) == 1:
                    publish(new, 1)

            publish(old, 0)
            with patch.object(Trajectories, "save", on_save):
                report = collect(root / "inbox", path, worker=2, tables=2, max_batches=3)
        self.assertEqual(report, {"batches": 3, "episodes": 3, "decisions": 8})
        self.assertEqual([row.version for row in emitted], [0, 0, 1])
        self.assertEqual([row.players.tolist() for row in emitted], [[1], [2, 2], [1]])
        self.assertEqual([row.action[0].item() for row in emitted], [0, 0, 1])
        self.assertEqual(emitted[1].action[2].item(), 0)

    def test_rank_collector_reloads_mix_and_batch_size_and_records_every_seat(self):
        plan = CollectPlan(player_counts=(2,), batch_decisions=1, uniform_mix=0)
        model = GameTransformer(TINY, SCHEMA)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.policy.bias[0] = 100
            model.value.bias.fill_(0.375)
        emitted = []
        persist = Trajectories.save
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "rank-2" / "latest-model.pt"
            path.parent.mkdir()
            (root / "best-model.pt").write_bytes(b"not a collection input")

            def publish(version, collect_plan):
                save_checkpoint(path, model, self.game.to_dict(), {
                    "version": version, "run_id": RUN_ID, "plan": collect_plan.to_dict(),
                })

            def on_save(batch, destination):
                persist(batch, destination)
                emitted.append(Trajectories.load(destination))
                if len(emitted) == 1:
                    publish(1, replace(plan, uniform_mix=1, batch_decisions=8))

            publish(0, plan)
            with patch.object(Trajectories, "save", on_save):
                report = collect(root / "inbox", path, worker=2, tables=1, precision="fp32", max_batches=2)
        self.assertEqual(report, {"batches": 2, "episodes": 3, "decisions": 12})
        self.assertEqual([(row.version, row.players.tolist()) for row in emitted],
                         [(0, [2, 2]), (1, [2, 2, 2, 2])])
        first, second = emitted
        torch.testing.assert_close(first.behavior_logp[first.action == 0], torch.zeros(2))
        torch.testing.assert_close(second.behavior_value, torch.full_like(second.behavior_value, 0.375))
        count = torch.tensor([mask.bit_count() for mask in second.legal.tolist()])
        torch.testing.assert_close(second.behavior_logp, -count.float().log())

    def test_competitive_promotion_requires_score_above_half_and_nonnegative_net(self):
        cases = (
            ((0.51, 0.51), (3, -1), False),
            ((0.49, 0.50), (2, 2), False),
            ((0.50, 0.50), (2, 2), False),
            ((0.47, 0.515), (0, 0), True),
            ((0.47, 0.61), (-1, -2), False),
            ((0.50, 0.51), (-2, 1), True),
            ((15 / 28, 46 / 168, 205 / 336), (1, 1, 1), False),
        )
        for scores, points, promoted in cases:
            counts = (2, 3, 4) if len(scores) == 3 else (2, 4)

            def match(candidate, best, game, players, deals, seed, **kwargs):
                i = counts.index(players)
                return HeadToHead(
                    players, deals, deals * 2 * (1 if players == 2 else players), scores[i], points[i], 0,
                    0, 0, None, 25, None, 25, deals * (2 if players == 2 else 2 * players * (players - 1)),
                    deals * (2 if players == 2 else players**2),
                )

            with self.subTest(scores=scores, points=points), TemporaryDirectory() as directory:
                root = Path(directory)
                game = GameConfig(cards_in_hand=3, required_sequences=1, max_turns=1)
                trainer = Trainer.open(root, {
                    "game": game.to_dict(), "torch_threads": 1, "eval_deals": 7 if len(counts) == 3 else 64,
                    "plan": {"player_counts": (1, *counts)},
                }, spec=TINY)
                trainer.learner.version = 2
                initial = trainer.learner.online.value.bias.detach().clone()
                with torch.no_grad():
                    trainer.learner.online.value.bias.fill_(3)
                with patch("src.training.train.head_to_head", match):
                    result = trainer.evaluate()
                self.assertEqual(result["promoted"], promoted)
                self.assertEqual([(row["players"], row["score"]) for row in result["best"]],
                                 list(zip(counts, scores)))
                best = load_checkpoint(root / "best-model.pt", SCHEMA)
                self.assertEqual(best.version, 2 if promoted else 0)
                state = torch.load(root / "latest-state.pt", weights_only=True)
                self.assertEqual(state["learner"]["version"], 2 if promoted else 0)
                expected = torch.full_like(initial, 3) if promoted else initial
                torch.testing.assert_close(state["learner"]["online"]["value.bias"], expected)
                torch.testing.assert_close(best.network.value.bias, expected)

    def test_external_collection_and_cold_evaluation_survive_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = Trainer.open(root, {
                "game": self.game.to_dict(), "plan": {"batch_decisions": 6},
                "actors": 0, "tables": 2, "torch_threads": 1, "batch_size": 2,
                "min_buffer_decisions": 2, "eval_every": 1, "eval_deals": 1,
            }, spec=TINY)
            for version, last_eval in ((1, 1), (2, 1), (3, 3)):
                result = collect(trainer.inbox, root / "latest-model.pt", worker=35, tables=2, max_batches=1)
                self.assertEqual(result["batches"], 1)
                self.assertEqual(trainer.run(max_updates=version, max_seconds=15), "max_updates")
                state = json.loads((root / "status.json").read_text())
                self.assertEqual((state["status"], state["version"]), ("max_updates", version))
                self.assertEqual(state["validation"]["version"], last_eval)
                self.assertEqual(set(state["validation"]), {"best", "promoted", "version"})
                self.assertEqual([row["matches"] for row in state["validation"]["best"]], [2, 6, 8])
                self.assertGreater(state["updates_per_sec"], 0)
                self.assertEqual(state["trained_decisions"], version * 4)
                checkpoint = load_checkpoint(root / "latest-model.pt", SCHEMA)
                self.assertEqual((checkpoint.version, checkpoint.meta["run_id"]), (version, trainer.run_id))
                trainer = Trainer.open(root, {"eval_every": 3} if version == 1 else {})
                self.assertEqual(trainer.learner.version, version)
                self.assertEqual(trainer.run_id, checkpoint.meta["run_id"])
