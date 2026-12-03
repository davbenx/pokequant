"""
tests/test_price_fetcher_image.py — Copertura per fetch_pricecharting_cover_image_url
(poke_quant/data/price_fetcher.py): estrazione dell'URL immagine reale del
prodotto, senza rete (risposta HTTP mockata).
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_quant.data.price_fetcher import fetch_pricecharting_cover_image_url

# HTML minimale ma realistico: una tabella di "prodotti simili" PRIMA di
# product_details (che il parser deve ignorare) e la copertina vera dopo.
_FAKE_HTML = """
<html><body>
<table>
<tr><td class="image"><img class="photo" src="https://storage.googleapis.com/images.pricecharting.com/WRONG_ONE/60.jpg" /></td></tr>
</table>
<div id="product_details">
    <div class="cover">
        <a href="#">
            <img src='https://storage.googleapis.com/images.pricecharting.com/correct-hash-here/240.jpg'
                 alt="Booster Box Prices" />
        </a>
    </div>
</div>
</body></html>
"""


def test_extracts_image_after_product_details_marker_not_the_similar_products_table():
    mock_resp = MagicMock()
    mock_resp.text = _FAKE_HTML
    mock_resp.raise_for_status = MagicMock()
    with patch("poke_quant.data.price_fetcher.requests.get", return_value=mock_resp):
        url = fetch_pricecharting_cover_image_url("pokemon-some-set", "booster-box")
    assert url == "https://storage.googleapis.com/images.pricecharting.com/correct-hash-here/240.jpg"


def test_returns_none_when_product_details_marker_missing():
    mock_resp = MagicMock()
    mock_resp.text = "<html><body>pagina di ricerca generica, nessun prodotto</body></html>"
    mock_resp.raise_for_status = MagicMock()
    with patch("poke_quant.data.price_fetcher.requests.get", return_value=mock_resp):
        url = fetch_pricecharting_cover_image_url("pokemon-broken-slug", "booster-box")
    assert url is None


def test_returns_none_on_network_error():
    with patch("poke_quant.data.price_fetcher.requests.get", side_effect=Exception("timeout")):
        url = fetch_pricecharting_cover_image_url("pokemon-some-set", "booster-box")
    assert url is None


def _make_response(status_code, text="", headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.headers = headers or {}
    if status_code >= 400:
        import requests as _requests
        resp.raise_for_status.side_effect = _requests.exceptions.HTTPError(f"{status_code}")
    else:
        resp.raise_for_status = MagicMock()
    return resp


def test_retries_after_429_and_succeeds_on_second_attempt():
    """Trovato verificando "molte immagini delle carte singole non le vedo": la
    dashboard richiede 30-60 immagini per pagina in burst, e una parte finisce
    rate-limited (429) da PriceCharting - prima nessun retry, un 429 isolato
    diventava un "None" cacheato per 7 giorni. Un 429 seguito da un successo
    deve restituire l'immagine, non arrendersi al primo tentativo."""
    responses = [_make_response(429, headers={"Retry-After": "0"}), _make_response(200, text=_FAKE_HTML)]
    with patch("poke_quant.data.price_fetcher.requests.get", side_effect=responses), \
         patch("poke_quant.data.price_fetcher.time.sleep") as mock_sleep:
        url = fetch_pricecharting_cover_image_url("pokemon-some-set", "booster-box")
    assert url == "https://storage.googleapis.com/images.pricecharting.com/correct-hash-here/240.jpg"
    mock_sleep.assert_called_once()


def test_gives_up_after_repeated_429_without_crashing():
    with patch("poke_quant.data.price_fetcher.requests.get", return_value=_make_response(429)), \
         patch("poke_quant.data.price_fetcher.time.sleep"):
        url = fetch_pricecharting_cover_image_url("pokemon-some-set", "booster-box")
    assert url is None


# --- 2026-12-03: backoff sui 429/5xx per le serie prezzi ------------------------

from poke_quant.data import price_fetcher as _pf


def test_get_with_backoff_recovers_from_429_respecting_retry_after():
    responses = [_make_response(429, headers={"Retry-After": "7"}), _make_response(200, text="ok")]
    with patch("poke_quant.data.price_fetcher.requests.get", side_effect=responses), \
         patch("poke_quant.data.price_fetcher.time.sleep") as sleep:
        resp = _pf.get_with_backoff("https://example.invalid/x")
    assert resp.text == "ok"
    sleep.assert_called_once_with(7.0)


def test_get_with_backoff_exponential_on_5xx_then_raises():
    with patch("poke_quant.data.price_fetcher.requests.get", return_value=_make_response(503)), \
         patch("poke_quant.data.price_fetcher.time.sleep") as sleep:
        with pytest.raises(Exception):
            _pf.get_with_backoff("https://example.invalid/x", max_attempts=3, base_wait_s=5.0)
    assert [c.args[0] for c in sleep.call_args_list] == [5.0, 10.0]


def test_get_with_backoff_does_not_retry_404():
    with patch("poke_quant.data.price_fetcher.requests.get", return_value=_make_response(404)) as get, \
         patch("poke_quant.data.price_fetcher.time.sleep") as sleep:
        with pytest.raises(Exception):
            _pf.get_with_backoff("https://example.invalid/x")
    assert get.call_count == 1
    sleep.assert_not_called()
