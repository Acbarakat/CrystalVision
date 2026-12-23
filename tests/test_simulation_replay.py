"""Save, load and replay games from seed + accepted actions (issue #30)."""

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

import crystalvision.simulate as simulate
from crystalvision import replay as replay_cli
from crystalvision.simulation.engine.abilities import ActivateAbility, PermanentRef
from crystalvision.simulation.engine.actions import (
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    PartyAttack,
    Pass,
    Payment,
    PlayCard,
)
from crystalvision.simulation.engine.clone import clone
from crystalvision.simulation.engine.replay import (
    FORMAT,
    KINDS,
    GameRecord,
    GameRecorder,
    RecordError,
    Replay,
    ReplayError,
    StateHasher,
    decode_action,
    encode_action,
    export_log,
    state_digest,
)
from crystalvision.simulation.engine.rules import IllegalAction
from tests.replay_support import (
    Scripted,
    build_game,
    finish_opening,
    play,
    play_on,
)

SEEDS = range(8)


def record_game(seed: int, *, track: list | None = None):
    """Play one scripted game under a recorder; return (game, record).

    ``track`` collects an independently computed state digest after every
    top-level step, to compare with the digests the recorder stored.
    """
    game = build_game(seed)
    script = Scripted(seed)
    script.install(game)
    recorder = GameRecorder.attach(game, meta={"decks": ["2016_FFVII", "2016_FFX"]})
    play(game, script)
    assert recorder.failed is None
    return game, recorder.record(), script


@pytest.fixture(scope="module")
def games():
    return {seed: record_game(seed) for seed in SEEDS}


# ----------------------------------------------------------------------
# Acceptance: identical game at every revision
# ----------------------------------------------------------------------
def test_replay_reproduces_every_revision_of_recorded_games(games):
    seen_kinds: Counter = Counter()
    seen_actions: Counter = Counter()
    for seed, (game, record, _script) in games.items():
        assert record.revisions > 20
        # Round-trip through the file text, then re-simulate headlessly.
        loaded = GameRecord.loads(record.dumps())
        assert loaded.steps == record.steps
        replay = Replay(loaded)
        digests = []
        for number in range(record.revisions):
            replay.forward()  # verifies the recorded digest at this revision
            digests.append(replay.hasher.digest(replay.game))
        assert digests == [step["digest"] for step in record.steps]
        assert replay.game.state.log == game.state.log
        assert replay.game.state.winner == game.state.winner
        assert replay.game.state.draw == game.state.draw
        assert state_digest(replay.game) == state_digest(game)
        for step in record.steps:
            seen_actions[step.get("action", {}).get("type", step["type"])] += 1
            seen_kinds.update(c["kind"] for c in step["choices"])
    # The scripted games cover the decision types the issue names.
    assert seen_actions["mulligan"] and seen_actions["start"]
    assert seen_actions["PlayCard"] and seen_actions["Attack"]
    assert seen_actions["Block"] and seen_actions["EndTurn"]
    for kind in ("ex_burst", "target", "multi_target", "search_choice", "optional"):
        assert seen_kinds[kind], kind


def test_recorded_digests_match_an_independent_hash_of_the_live_game():
    game = build_game(3)
    script = Scripted(3)
    script.install(game)
    recorder = GameRecorder.attach(game)
    hasher = StateHasher()  # not the recorder's: hashes the live game on its own
    assert hasher.digest(game) == recorder.initial_digest
    digests = []
    first = game.state.turn_player
    for seat in (first, 1 - first):
        if script.choose_mulligan(game, seat):
            game.mulligan(seat)
            digests.append(hasher.digest(game))
    game.start()
    digests.append(hasher.digest(game))
    while not game.over:
        actions = game.legal_actions()
        game.apply(script.choose(game, actions), player_index=game.decision_player)
        digests.append(hasher.digest(game))
    assert digests == [step["digest"] for step in recorder.steps]
    assert len(set(digests)) > len(digests) // 2  # the digest tracks real change


def test_recorded_choices_name_the_options_offered(games):
    _game, record, _script = games[7]
    picks = [
        choice
        for step in record.steps
        for choice in step["choices"]
        if choice["kind"] in ("target", "search_choice")
    ]
    assert picks
    for choice in picks:
        assert set(choice) <= {"kind", "pick", "label"}
        assert choice["pick"] is None or isinstance(choice["pick"], int)


# ----------------------------------------------------------------------
# Acceptance: save at/after each decision type, reload, continue identically
# ----------------------------------------------------------------------
def decision_revisions(record: GameRecord) -> dict[str, list[int]]:
    """Revisions (steps applied) right after each decision type occurred."""
    found: dict[str, list[int]] = {}
    for number, step in enumerate(record.steps, start=1):
        kinds = [step["type"]]
        if step["type"] == "action":
            action = step["action"]
            kinds.append(action["type"])
            if action.get("payment"):
                kinds.append("payment")
        kinds.extend(c["kind"] for c in step["choices"])
        for kind in kinds:
            found.setdefault(kind, []).append(number)
    return found


def resume_and_finish(record: GameRecord, tmp_path: Path, seed: int, revision: int):
    """Save ``record`` cut at ``revision``, load it, play the game out."""
    path = tmp_path / f"save-{seed}-{revision}.json"
    record.prefix(revision).save(path)
    loaded = GameRecord.load(path)
    replay = Replay(loaded)
    game = replay.resume()
    script = Scripted(seed)
    script.install(game)
    recorder = GameRecorder.attach(game, record=loaded)
    play(game, script)
    return game, recorder.record()


def test_save_at_each_decision_type_reload_and_continue_to_identical_end(
    games, tmp_path
):
    covered: set[str] = set()
    for seed, (game, record, _script) in games.items():
        for kind, revisions in decision_revisions(record).items():
            # Right after the first, a middle and the last of this decision type.
            for revision in {
                revisions[0],
                revisions[len(revisions) // 2],
                revisions[-1],
            }:
                resumed, resumed_record = resume_and_finish(
                    record, tmp_path, seed, revision
                )
                assert resumed_record.steps == record.steps, (seed, kind, revision)
                assert resumed.state.log == game.state.log
                assert resumed.state.winner == game.state.winner
                assert state_digest(resumed) == state_digest(game)
                covered.add(kind)
    assert {"mulligan", "start", "PlayCard", "payment", "Attack", "Block"} <= covered
    assert {
        "ex_burst",
        "target",
        "multi_target",
        "search_choice",
        "optional",
    } <= covered


def test_resume_from_every_revision_of_one_game(games, tmp_path):
    game, record, _script = games[5]
    for revision in range(0, record.revisions + 1, 4):
        resumed, resumed_record = resume_and_finish(record, tmp_path, 5, revision)
        assert resumed_record.steps == record.steps, revision
        assert state_digest(resumed) == state_digest(game)


def test_resume_between_the_two_mulligans(tmp_path):
    # A save after the first seat's mulligan, before the second seat decides.
    for seed in range(40):
        game, record, _script = record_game(seed)
        mulligans = [
            n for n, step in enumerate(record.steps, 1) if step["type"] == "mulligan"
        ]
        if len(mulligans) == 2:
            break
    else:
        pytest.skip("no seed with both seats mulliganing")
    resumed, resumed_record = resume_and_finish(record, tmp_path, seed, mulligans[0])
    assert resumed_record.steps == record.steps
    assert state_digest(resumed) == state_digest(game)


# ----------------------------------------------------------------------
# Stepping: forward, back and to any revision, re-simulated from the seed
# ----------------------------------------------------------------------
def test_replay_goes_forward_back_and_to_any_revision(games):
    _game, record, _script = games[2]
    replay = Replay(record)
    assert replay.revision == 0
    for _ in range(10):
        replay.forward()
    assert replay.revision == 10
    ten = state_digest(replay.game)
    replay.back()
    assert replay.revision == 9
    replay.goto(10)
    assert state_digest(replay.game) == ten
    replay.goto(3)  # backwards by several revisions
    assert replay.revision == 3
    assert replay.hasher.digest(replay.game) == record.steps[2]["digest"]
    replay.goto(0)
    assert replay.hasher.digest(replay.game) == record.initial_digest
    with pytest.raises(RecordError, match="start"):
        replay.back()
    replay.run()
    assert replay.at_end
    with pytest.raises(RecordError, match="end"):
        replay.forward()
    with pytest.raises(RecordError, match="outside"):
        replay.goto(record.revisions + 1)
    with pytest.raises(RecordError, match="outside"):
        record.prefix(-1)


# ----------------------------------------------------------------------
# Acceptance: corrupt / truncated files fail readably
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def saved_text(games):
    return games[1][1].dumps()


def test_every_truncation_of_a_save_file_is_rejected_readably(saved_text):
    cuts = sorted(set(range(0, len(saved_text), max(1, len(saved_text) // 150))))
    for cut in cuts:
        with pytest.raises(RecordError) as caught:
            GameRecord.loads(saved_text[:cut], "save.json")
        assert "save.json" in str(caught.value)
    # The whole text still loads.
    assert GameRecord.loads(saved_text).revisions > 0


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(format="something else"), "not a CrystalVision"),
        (lambda d: d.update(version=99), "newer"),
        (lambda d: d.update(version="1"), "version"),
        (lambda d: d.pop("steps"), "truncated"),
        (lambda d: d.pop("checksum"), "truncated"),
        (lambda d: d["steps"].pop(), "truncated or edited"),
        (lambda d: d["steps"][3].update(type="bogus"), "checksum"),
        (lambda d: d["game"].update(seed=123), "checksum"),
        (lambda d: d["steps"].reverse(), "checksum"),
        (lambda d: d.update(initial_digest="x"), "digest"),
    ],
)
def test_corrupt_save_files_are_rejected(saved_text, mutate, message):
    data = json.loads(saved_text)
    mutate(data)
    with pytest.raises(RecordError, match=message):
        GameRecord.loads(json.dumps(data))


@pytest.mark.parametrize("text", ["", "   ", "null", "[]", "42", '"x"', "{}"])
def test_non_records_are_rejected(text):
    with pytest.raises(RecordError):
        GameRecord.loads(text)


def test_missing_and_unreadable_files_are_rejected(tmp_path):
    with pytest.raises(RecordError, match="does not exist"):
        GameRecord.load(tmp_path / "nope.json")
    (tmp_path / "bin.json").write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(RecordError, match="cannot be read"):
        GameRecord.load(tmp_path / "bin.json")
    with pytest.raises(RecordError, match="cannot be read"):
        GameRecord.load(tmp_path)  # a directory


def resealed(data: dict) -> GameRecord:
    """Edit a record and fix its checksum, as a malicious/buggy writer could."""
    from crystalvision.simulation.engine.replay import _checksum

    data["checksum"] = _checksum(data["game"], data["steps"], data["initial_digest"])
    return GameRecord.from_dict(data)


def test_a_record_that_no_longer_matches_the_engine_fails_at_its_revision(
    saved_text,
):
    # A wrong state digest (e.g. other card data) is named by revision.
    data = json.loads(saved_text)
    data["steps"][6]["digest"] = "0" * 64
    data["final"]["digest"] = data["steps"][-1]["digest"]
    with pytest.raises(ReplayError, match="revision 7"):
        Replay(resealed(data)).run()

    # A choice the engine never asks for.
    data = json.loads(saved_text)
    index = next(n for n, s in enumerate(data["steps"]) if s["choices"])
    data["steps"][index]["choices"].append({"kind": "optional", "value": True})
    with pytest.raises(ReplayError, match=f"revision {index + 1}"):
        Replay(resealed(data)).run()

    # A missing choice.
    data = json.loads(saved_text)
    index = next(n for n, s in enumerate(data["steps"]) if s["choices"])
    data["steps"][index]["choices"].pop()
    with pytest.raises(ReplayError, match=f"revision {index + 1}"):
        Replay(resealed(data)).run()

    # An action that is illegal in that state.
    data = json.loads(saved_text)
    index = next(
        n
        for n, s in enumerate(data["steps"])
        if s.get("action", {}).get("type") == "Block"
    )
    data["steps"][index]["action"] = {"type": "Attack", "forward_index": 9}
    with pytest.raises(ReplayError, match=f"revision {index + 1}"):
        Replay(resealed(data)).run()

    # A different initial state: the card data differs from the record's.
    data = json.loads(saved_text)
    data["initial_digest"] = "1" * 64
    with pytest.raises(ReplayError, match="initial state"):
        Replay(resealed(data))

    # A card the database does not have.
    data = json.loads(saved_text)
    data["game"]["decks"][0][0] = "9-999Z"
    with pytest.raises(ReplayError, match="9-999Z"):
        Replay(resealed(data))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["game"].update(seed="7"), "seed"),
        (lambda d: d["game"].update(names=["only one"]), "names"),
        (lambda d: d["game"]["decks"].pop(), "decks"),
        (lambda d: d["game"].update(first_player=2), "first_player"),
        (lambda d: d["game"]["rules"].pop("max_turns"), "rules"),
        (
            lambda d: d["game"].update(selector_sets=[{"from": 0, "kinds": ["x"]}]),
            "selector",
        ),
        (lambda d: d["steps"][2].update(digest="abc"), "step 2"),
        (lambda d: d["steps"][2].update(choices=3), "step 2"),
        (lambda d: d["steps"][2].update(choices=[{"kind": "nope"}]), "step 2"),
        (lambda d: d["steps"][2].update(choices=[{"kind": "target"}]), "step 2"),
        (lambda d: d["steps"][2].update(player=5, type="mulligan"), "step 2"),
        (lambda d: d["steps"].__setitem__(2, 5), "step 2"),
    ],
)
def test_structurally_invalid_records_are_rejected_even_with_a_valid_checksum(
    saved_text, mutate, message
):
    data = json.loads(saved_text)
    mutate(data)
    with pytest.raises(RecordError, match=message):
        resealed(data)


def test_an_unknown_action_type_is_rejected(saved_text):
    data = json.loads(saved_text)
    index = next(n for n, s in enumerate(data["steps"]) if s["type"] == "action")
    data["steps"][index]["action"] = {"type": "Cheat"}
    with pytest.raises(RecordError, match=f"step {index}.*Cheat|Not an action"):
        resealed(data)
    data["steps"][index]["action"] = {"type": "Attack", "forward_index": 0, "x": 1}
    with pytest.raises(RecordError, match="unknown field"):
        resealed(data)
    data["steps"][index]["action"] = {"type": "Attack"}
    with pytest.raises(RecordError, match="Invalid Attack"):
        resealed(data)


def test_saving_is_atomic(tmp_path, games, monkeypatch):
    _game, record, _script = games[0]
    path = tmp_path / "game.json"
    record.save(path)
    before = path.read_text()
    # A failure while writing leaves the previous file untouched, no temp litter.
    monkeypatch.setattr(
        GameRecord, "dumps", lambda self: (_ for _ in ()).throw(OSError("disk full"))
    )
    with pytest.raises(OSError, match="disk full"):
        record.save(path)
    assert path.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["game.json"]


# ----------------------------------------------------------------------
# Headless replay needs no UI
# ----------------------------------------------------------------------
def test_replay_runs_without_ui_modules(games, tmp_path):
    path = tmp_path / "game.json"
    games[4][1].save(path)
    code = (
        "import sys\n"
        "from crystalvision.simulation.engine.replay import GameRecord, Replay\n"
        f"game = Replay(GameRecord.load({str(path)!r})).run()\n"
        "assert game.over or game.state.turn > 1\n"
        "banned = [m for m in ('pygame', 'crystalvision.simulation.engine.ui',"
        " 'crystalvision.simulation.render', 'crystalvision.simulation.llm') "
        "if m in sys.modules]\n"
        "print('banned:', banned)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[1]), **_env()},
    )
    assert out.returncode == 0, out.stderr
    assert "banned: []" in out.stdout


def _env() -> dict:
    import os

    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


# ----------------------------------------------------------------------
# Action codec
# ----------------------------------------------------------------------
ACTIONS = [
    PlayCard(3),
    PlayCard(0, Payment(backups=(0, 1), backup_elements=("Fire", "Ice"))),
    PlayCard(
        2,
        Payment(
            discards=(1,),
            discard_elements=("Wind",),
            spent_cp=("Wind", "Wind"),
            special_discard=0,
            sacrifice_backup=1,
            cost_discard=2,
            sacrifice_forward=0,
            dull_character=("backups", 1),
        ),
    ),
    Attack(1),
    PartyAttack((0, 2)),
    Block(0),
    Pass(),
    EndTurn(),
    DiscardToHandLimit((1, 4)),
    ActivateAbility("1-001H:0", PermanentRef(0, "forwards", 2), None),
    ActivateAbility(
        "x", PermanentRef(1, "backups", 0), PermanentRef(0, "forwards", 1), Payment()
    ),
]


@pytest.mark.parametrize("action", ACTIONS, ids=repr)
def test_actions_round_trip_through_json(action):
    data = json.loads(json.dumps(encode_action(action)))
    assert decode_action(data) == action
    assert type(decode_action(data)) is type(action)


def test_only_actions_are_recorded():
    with pytest.raises(RecordError, match="Cannot record"):
        encode_action("EndTurn")
    with pytest.raises(RecordError):
        decode_action({"type": "Payment"})  # a value type, not an action


# ----------------------------------------------------------------------
# Recorder behaviour
# ----------------------------------------------------------------------
def test_rejected_actions_are_not_recorded():
    game = build_game(1)
    script = Scripted(1)
    script.install(game)
    recorder = GameRecorder.attach(game)
    finish_opening(game, script)
    before = len(recorder.steps)
    digest = state_digest(game)
    with pytest.raises(IllegalAction):
        game.apply(Attack(forward_index=7))
    with pytest.raises(IllegalAction):
        game.apply(EndTurn(), player_index=1 - game.decision_player)
    assert len(recorder.steps) == before
    assert state_digest(game) == digest
    play_on(game, script)  # recording carries on after the rejections
    assert Replay(recorder.record()).run().state.log == game.state.log


def test_the_recorder_refuses_unreproducible_games():
    game = build_game(1)
    game.seed = None
    with pytest.raises(RecordError, match="seed"):
        GameRecorder.attach(game)
    game = build_game(1)
    GameRecorder.attach(game)
    with pytest.raises(RecordError, match="already"):
        GameRecorder.attach(game)


def test_selectors_installed_after_the_recorder_fail_loudly_not_silently():
    game = build_game(1)
    GameRecorder.attach(game)
    game.ex_burst_selector = lambda *_: True  # a late UI hook replaces the wrapper
    with pytest.raises(RecordError, match="ex_burst selector was replaced"):
        game.mulligan(0)
    game = build_game(1)
    GameRecorder.attach(game)
    game.job_selector = lambda *_: "Warrior"  # was None when attached
    with pytest.raises(RecordError, match="job selector was replaced"):
        game.start()


def test_detach_restores_the_selectors():
    game = build_game(1)
    original = game.ex_burst_selector
    recorder = GameRecorder.attach(game)
    assert game.ex_burst_selector is not original
    recorder.detach()
    assert game.ex_burst_selector is original
    assert game.recorder is None


def test_a_continued_record_must_start_at_its_head():
    game, record, _script = record_game(2)
    fresh = build_game(2)
    with pytest.raises(RecordError, match="not at the end"):
        GameRecorder.attach(fresh, record=record)
    assert fresh.recorder is None
    assert fresh.ex_burst_selector.__name__ != "recorded"  # selectors restored


def test_clones_share_but_never_write_to_the_recorder():
    game = build_game(2)
    script = Scripted(2)
    script.install(game)
    recorder = GameRecorder.attach(game)
    finish_opening(game, script)
    steps = len(recorder.steps)
    twin = clone(game)
    assert twin.recorder is recorder
    play_on(twin, script, max_steps=40)  # speculative play on the copy
    assert len(recorder.steps) == steps
    assert recorder.failed is None
    play_on(game, script, max_steps=5)  # the real game still records
    assert len(recorder.steps) > steps


def test_selector_configurations_changing_across_a_resume_are_replayed(tmp_path):
    # Played with a bare engine (default selectors), resumed with the full
    # scripted set: each part replays with the selectors it was recorded with.
    game = build_game(6)
    recorder = GameRecorder.attach(game)
    script = Scripted(6)
    finish_opening(game, script)
    play_on(game, script, max_steps=30)
    cut = recorder.record()
    assert [s["kinds"] for s in cut.game["selector_sets"]] == [
        sorted(recorder._wrapped)
    ]
    resumed = Replay(cut).resume()
    script.install(resumed)
    continued = GameRecorder.attach(resumed, record=cut)
    play_on(resumed, script, max_steps=30)
    record = continued.record()
    sets = record.game["selector_sets"]
    assert len(sets) == 2 and sets[1]["from"] == cut.revisions
    assert set(sets[0]["kinds"]) < set(sets[1]["kinds"])
    replayed = Replay(GameRecord.loads(record.dumps())).run()
    assert state_digest(replayed) == state_digest(resumed)


def test_every_selector_kind_maps_to_a_real_attribute():
    game = build_game(1)
    for name, spec in KINDS.items():
        owner = game.ability_resolver if spec.owner == "resolver" else game
        assert hasattr(owner, spec.attr) or name == "hand", name


def test_showdown_and_start_are_recorded_in_order(tmp_path):
    game = build_game(4)
    recorder = GameRecorder.attach(game)
    game.deal_showdown_damage()
    script = Scripted(4)
    finish_opening(game, script)
    play_on(game, script, max_steps=20)
    kinds = [step["type"] for step in recorder.steps[:3]]
    assert kinds[0] == "showdown" and recorder.steps[-1]["type"] == "action"
    replayed = Replay(recorder.record()).run()
    assert state_digest(replayed) == state_digest(game)
    assert replayed.rules.ex_burst_on_lethal_damage is False
    assert all(len(p.damage_zone) == 6 for p in replayed.state.players) or game.over


# ----------------------------------------------------------------------
# Human-picker-driven game through the pygame UI
# ----------------------------------------------------------------------
def make_ui(monkeypatch, game, script):
    """A PygameUI whose human pickers are answered by ``script`` (seat 1 too)."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    ui = PygameUI(
        game,
        human_player=0,
        ai_delay_ms=0,
        end_delay_ms=0,
        ai_agent=script,
    )
    monkeypatch.setattr(ui, "_draw", lambda *_a, **_k: None)
    monkeypatch.setattr(ui, "_wait", lambda *_a, **_k: True)
    monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
    # The pickers a human would click through, replaced by the script.
    monkeypatch.setattr(ui, "_choose", lambda actions: script.choose(game, actions))
    monkeypatch.setattr(
        ui,
        "_choose_mulligan",
        lambda seat=None: script.choose_mulligan(game, seat or 0),
    )
    monkeypatch.setattr(
        ui, "_choose_ex_burst", lambda card, seat: script.ex_burst(game, seat, card)
    )
    monkeypatch.setattr(
        ui,
        "_choose_permanent",
        lambda refs, source, allow_none=False: script.target(
            game, game.decision_player, source, tuple(refs)
        ),
    )
    monkeypatch.setattr(
        ui,
        "_choose_permanents",
        lambda refs, source, low, high: script.multi_target(
            game, game.decision_player, source, tuple(refs), low, high
        ),
    )
    monkeypatch.setattr(
        ui,
        "_choose_card",
        lambda choices, source, requirement, allow_fail=True, **_o: script.search(
            game, 0, source, tuple(choices), requirement, not allow_fail
        ),
    )
    return ui


def run_ui_game(monkeypatch, seed, *, steps=5000, saved=None):
    script = Scripted(seed)
    if saved is None:
        game = build_game(seed)
    else:
        game = Replay(saved).resume()
    ui = make_ui(monkeypatch, game, script)
    ui.max_steps = steps
    recorder = GameRecorder.attach(game, record=saved)  # after the UI's hooks
    if saved is None:
        ui.start_with_mulligan()
    ui.play()
    return game, recorder.record()


def test_a_ui_driven_game_is_recorded_saved_resumed_and_replayed(monkeypatch, tmp_path):
    pytest.importorskip("pygame")
    for seed in (3, 7):
        game, record = run_ui_game(monkeypatch, seed)
        assert game.over
        kinds = Counter(c["kind"] for step in record.steps for c in step["choices"])
        assert kinds["target"] and kinds["ex_burst"]
        assert any(
            step["type"] == "action"
            and step["action"]["type"] == "PlayCard"
            and step["action"]["payment"]
            for step in record.steps
        )
        replayed = Replay(GameRecord.loads(record.dumps())).run()
        assert replayed.state.log == game.state.log
        assert state_digest(replayed) == state_digest(game)

        # Stop partway (window closed), save, resume in a new UI, finish.
        _partial, cut = run_ui_game(monkeypatch, seed, steps=25)
        cut.save(tmp_path / "partial.json")
        saved = GameRecord.load(tmp_path / "partial.json")
        assert 0 < saved.revisions < record.revisions
        resumed, resumed_record = run_ui_game(monkeypatch, seed, saved=saved)
        assert resumed_record.steps == record.steps
        assert state_digest(resumed) == state_digest(game)


# ----------------------------------------------------------------------
# CLIs
# ----------------------------------------------------------------------
DECKS = ["2016_FFVII", "2016_FFX"]


def test_simulate_save_then_replay_cli(tmp_path, capsys):
    path = tmp_path / "game.json"
    assert (
        simulate.main([*DECKS, "--seed", "5", "--max-turns", "8", "--save", str(path)])
        == 0
    )
    out = capsys.readouterr().out
    assert "Saved" in out and "revisions" in out
    record = GameRecord.load(path)
    assert record.game["seed"] == 5
    assert record.meta["decks"] == DECKS
    assert record.steps[-1]["type"] == "action"

    assert replay_cli.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert (
        "Verified" in out and f"[revision {record.revisions}/{record.revisions}]" in out
    )

    assert replay_cli.main([str(path), "--to", "3"]) == 0
    assert "[revision 3/" in capsys.readouterr().out


def test_simulate_save_is_reproducible_for_a_fixed_seed(tmp_path):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    for path in (first, second):
        simulate.main([*DECKS, "--seed", "9", "--max-turns", "6", "--save", str(path)])
    one, two = GameRecord.load(first), GameRecord.load(second)
    assert one.steps == two.steps and one.game == two.game


def test_simulate_resume_continues_a_saved_game(tmp_path, capsys):
    path = tmp_path / "game.json"
    # Stop early: 20 actions, the game is not over.
    simulate.main([*DECKS, "--seed", "6", "--max-steps", "20", "--save", str(path)])
    early = GameRecord.load(path)
    capsys.readouterr()

    simulate.main(["--resume", str(path), "--max-steps", "15"])
    out = capsys.readouterr().out
    assert f"Resumed {path} at revision {early.revisions}" in out
    later = GameRecord.load(path)  # written back to the same file
    assert later.steps[: early.revisions] == early.steps
    assert later.revisions == early.revisions + 15
    assert Replay(later).run().state.turn >= 1

    other = tmp_path / "copy.json"
    simulate.main(["--resume", str(path), "--max-steps", "5", "--save", str(other)])
    assert GameRecord.load(path).revisions == later.revisions  # untouched
    assert GameRecord.load(other).revisions == later.revisions + 5


def test_simulate_resume_and_save_errors_are_readable(tmp_path, capsys):
    missing = tmp_path / "missing.json"
    with pytest.raises(SystemExit) as caught:
        simulate.main(["--resume", str(missing)])
    assert caught.value.code == 2
    assert "does not exist" in capsys.readouterr().err

    path = tmp_path / "game.json"
    simulate.main([*DECKS, "--seed", "1", "--max-turns", "3", "--save", str(path)])
    path.write_text(path.read_text()[:300])
    with pytest.raises(SystemExit):
        simulate.main(["--resume", str(path)])
    assert "corrupt or truncated" in capsys.readouterr().err

    for argv in (
        [*DECKS, "--resume", str(path)],
        ["--resume", str(path), "--seed", "3"],
        ["only_one_deck"],
        [],
    ):
        with pytest.raises(SystemExit):
            simulate.main(argv)
        capsys.readouterr()


def test_replay_cli_reports_a_bad_file_without_a_traceback(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text('{"format": "x"')
    assert replay_cli.main([str(path)]) == 2
    assert "error:" in capsys.readouterr().err
    assert replay_cli.main([str(tmp_path / "nope.json")]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_replay_cli_steps_forward_and_back(tmp_path, capsys, monkeypatch):
    path = tmp_path / "game.json"
    simulate.main([*DECKS, "--seed", "5", "--max-turns", "4", "--save", str(path)])
    capsys.readouterr()
    commands = iter(["n", "", "n", "p", "g 2", "bogus", "g 99999", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(commands))
    assert replay_cli.main([str(path), "--step"]) == 0
    out = capsys.readouterr().out
    revisions = [int(n) for n in re.findall(r"\[revision (\d+)/", out)]
    assert revisions == [0, 1, 2, 3, 2, 2]
    assert "Unknown command" in out and "outside" in out


def test_log_export_is_readable_and_filtered(games, tmp_path, capsys):
    game, record, _script = games[3]
    text = export_log(record)
    assert text.startswith("Player 1 vs Player 2\nSeed: 3\n")
    for line in game.state.log:
        assert any(line in out_line for out_line in text.splitlines()) or (
            "finds no card" in text or "plays no card" in text
        )
    assert "-- revision 1:" in text
    # The shareable export never prints action detail; "all" does.
    assert "PlayCard(" not in text and "hand_index" not in text
    assert "PlayCard(hand_index=" in export_log(record, reveal_mode="all")

    early = export_log(record, revision=5)
    assert "-- revision 5:" in early and "-- revision 6:" not in early

    out = tmp_path / "log.txt"
    path = tmp_path / "game.json"
    record.save(path)
    assert replay_cli.main([str(path), "--log", str(out)]) == 0
    assert out.read_text() == text
    assert replay_cli.main([str(path), "--log"]) == 0
    assert capsys.readouterr().out.endswith(text)


def test_log_export_redacts_hidden_information_like_the_board():
    from crystalvision.simulation.render import visible_log_entries

    game, record, _script = record_game(3)
    shared = export_log(record, reveal_mode="forget").splitlines()
    for line in visible_log_entries(game.state.log, reveal_mode="forget"):
        assert any(line in s for s in shared)


def test_format_identifier_is_stable():
    assert FORMAT == "crystalvision.game-record"
    game, record, _script = record_game(0)
    data = record.to_dict()
    assert data["format"] == FORMAT and data["version"] == 1
    assert data["final"] == {
        "revisions": record.revisions,
        "digest": record.steps[-1]["digest"],
    }


def test_a_showdown_game_saved_by_the_cli_replays_exactly(tmp_path):
    path = tmp_path / "showdown.json"
    simulate.main([*DECKS, "--seed", "4", "--showdown", "--save", str(path)])
    record = GameRecord.load(path)
    kinds = [step["type"] for step in record.steps]
    assert kinds.index("showdown") < kinds.index("start")  # mulligans, damage, start
    game = Replay(record).run()
    assert game.over and game.rules.ex_burst_on_lethal_damage is False
    assert replay_cli.main([str(path)]) == 0
