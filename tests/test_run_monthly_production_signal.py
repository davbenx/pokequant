"""
tests/test_run_monthly_production_signal.py — Test per scripts/run_monthly_production_signal.py.

BUG TROVATO (audit performance/bug richiesto dall'utente, 2026-09-29):
run_step() non segnalava mai un fallimento oltre a un print su stdout -
main() proseguiva comunque attraverso tutti gli step successivi (incluso
l'invio del segnale via Telegram) indipendentemente dall'esito di
rebuild_prices_with_real_fx.py/flag_unreliable_assets.py, presentando dati
potenzialmente vecchi come se fossero freschi, senza nessuna traccia visibile
all'utente (solo nel log stdout della GitHub Action, che nessuno legge di
routine).
"""

from unittest.mock import patch, MagicMock

from scripts.run_monthly_production_signal import run_step, _prepend_failure_warning


@patch("scripts.run_monthly_production_signal.subprocess.run")
def test_run_step_returns_true_on_success(mock_run):
    mock_run.return_value = MagicMock(returncode=0)
    assert run_step("ok step", ["scripts/fake.py"]) is True


@patch("scripts.run_monthly_production_signal.subprocess.run")
def test_run_step_returns_false_on_failure(mock_run):
    mock_run.return_value = MagicMock(returncode=1)
    assert run_step("failing step", ["scripts/fake.py"]) is False


def test_prepend_failure_warning_noop_when_no_failures():
    assert _prepend_failure_warning("segnale mensile", []) == "segnale mensile"


def test_prepend_failure_warning_flags_failed_steps():
    msg = _prepend_failure_warning("segnale mensile", ["Ricostruzione prezzi con FX reale"])
    assert msg.startswith("🚨 ATTENZIONE")
    assert "Ricostruzione prezzi con FX reale" in msg
    assert msg.endswith("segnale mensile")


# --- 2026-12-03: scoperta non bloccante + prezzi non aggiornati ------------------

import json

import pytest

import scripts.run_monthly_production_signal as runner


def test_optional_discovery_failure_is_informational_not_alarm():
    msg = _prepend_failure_warning("segnale", [], ["Scoperta nuovi set sealed"])
    assert "🚨" not in msg
    assert "Scoperta nuovi set sealed" in msg
    assert msg.endswith("segnale")


def _run_main(monkeypatch, tmp_path, failing: set, report: dict = None, sent: bool = True):
    """Esegue main() con step, messaggio e Telegram finti; ritorna (exit_code, messaggio_inviato)."""
    monkeypatch.setattr(runner, "run_step", lambda d, args: d not in failing)
    monkeypatch.setattr(runner, "build_message", lambda stale_ids=frozenset(), stale_note="":
                        f"BODY stale={sorted(stale_ids)} note={stale_note}")
    report_path = tmp_path / "price_refresh_report.json"
    if report is not None:
        report_path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(runner, "REFRESH_REPORT_PATH", report_path)
    sent_msgs = []
    monkeypatch.setattr(runner, "send_telegram_message", lambda m: sent_msgs.append(m) or sent)
    try:
        runner.main()
        code = 0
    except SystemExit as e:
        code = e.code
    return code, sent_msgs[0]


def test_main_does_not_fail_when_only_discovery_fails(monkeypatch, tmp_path):
    # Regressione: le run di ottobre/novembre erano rosse (e non committavano
    # i dati) solo perche' pokemontcg.io/PriceCharting non rispondevano agli
    # step di scoperta.
    code, msg = _run_main(monkeypatch, tmp_path, {"Scoperta nuovi set sealed", "Scoperta nuovi box Pokemon Cinese"})
    assert code == 0
    assert "🚨" not in msg and "Scoperta nuovi box Pokemon Cinese" in msg


def test_main_fails_when_price_rebuild_fails(monkeypatch, tmp_path):
    code, msg = _run_main(monkeypatch, tmp_path, {"Ricostruzione prezzi con FX reale (sealed + graded singles)"})
    assert code == 1
    assert msg.startswith("🚨 ATTENZIONE")


def test_main_marks_stale_assets_from_refresh_report(monkeypatch, tmp_path):
    report = {"attempted": 100, "updated": 97, "failed": 3, "stale_fraction": 0.03,
              "early_stop": False, "failed_item_ids": ["a", "b", "c"]}
    code, msg = _run_main(monkeypatch, tmp_path, set(), report)
    assert code == 0
    assert "stale=['a', 'b', 'c']" in msg
    assert "3/100" in msg


def test_main_emits_annotation_when_telegram_not_sent(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    code, _ = _run_main(monkeypatch, tmp_path, set(), sent=False)
    assert code == 0
    assert "::warning::Segnale mensile NON inviato su Telegram" in capsys.readouterr().out
