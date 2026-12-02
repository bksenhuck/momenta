from __future__ import annotations

import pytest

from momenta.analysis.text_filters import (
    TextFilter,
    default_meta_patterns,
    default_navigation_patterns,
)

NAV = TextFilter(default_navigation_patterns())
META = TextFilter(default_meta_patterns())


@pytest.mark.parametrize(
    "text",
    [
        "Vídeo começa em 10:05",
        "Informação útil: programa começa de fato aos 10:08",
        "O vídeo começa (de verdade) no 10:06",
        "10:11 o vídeo começa",
        "O react começa no minuto 10:10",
        "Começa em 10:01",
        "10:05 Começa aqui rapaziada",
        "Vinheta aos 4:16",
        "pula pra 12:30",
        "A partir de 3:40 que fica bom",
        "10:06 Começa 🤌🏻🎁",
        "Começa lá pelos 10:00",
        "10:04 - aqui que começa os vídeos",
    ],
)
def test_navigation_detected(text: str) -> None:
    assert NAV.matches(text)


@pytest.mark.parametrize(
    "text",
    [
        "21:22 VSR kkkkk",
        "24:01 é o Walace Borges fazendo Uber e ninguém percebeu?",
        "43:18 O vídeo era verdadeiro rapaziada",
        "36:00 começou a chorar de rir",
        "Melhor momento 28:16",
    ],
)
def test_genuine_timestamp_comments_kept(text: str) -> None:
    assert not NAV.matches(text)


@pytest.mark.parametrize(
    "text",
    [
        "Sugestão de tema: o melhor carro antigo produzido no Brasil",
        "TEMA: Melhores propagandas",
        "Faz react de Hermes e Renato",
        "Tem q fazer react dos vídeos do pânico",
        "Ideia de vídeo: tierlist",
        "Faltou a família sacana",
        "Próximo episódio podia ser sobre novelas",
        "Tinha que fazer um De sola a Dez dos melhores clássicos",
        "Famílias Famosas: A Grande Família, Os Flinstones, Os Simpsons, Família Urso",
    ],
)
def test_meta_detected(text: str) -> None:
    assert META.matches(text)


@pytest.mark.parametrize(
    "text",
    [
        "Para casar não precisa de crisma, precisa de batismo",
        "O repórter Pacheco é simplesmente fantástico",
        "Som ambiente kkkkkk",
    ],
)
def test_topic_comments_kept(text: str) -> None:
    assert not META.matches(text)


def test_empty_filter_matches_nothing() -> None:
    assert not TextFilter([]).matches("qualquer coisa")
