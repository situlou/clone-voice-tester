from cvt_scoring import text_norm


def test_basic_cleanup():
    assert text_norm.basic("¿Mañana, a las 8:00?") == "manana a las ocho"
    assert text_norm.basic("Él   comió  PAN.") == "el comio pan"


def test_caribbean_forms_match_standard():
    assert text_norm.tolerant("los mismos") == text_norm.tolerant("lo mimmo")
    assert text_norm.tolerant("porque") == text_norm.tolerant("polque")
    assert text_norm.tolerant("cansado") == text_norm.tolerant("cansao")
    assert text_norm.tolerant("comer") == text_norm.tolerant("comel")


def test_word_internal_r_and_double_r_kept():
    assert text_norm.tolerant("perro") == "pero"
    assert text_norm.tolerant("caro") == "caro"


def test_different_words_stay_different():
    assert text_norm.tolerant("casa") != text_norm.tolerant("cosa")
