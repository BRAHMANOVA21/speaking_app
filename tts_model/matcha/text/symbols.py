"""Символы для азербайджанского: обучение по буквам (орфография почти фонетическая)."""
_pad = "_"
_punctuation = ';:,.!?¡¿—…"«»“” '
_extra = "-'"
_letters = "abcçdeəfgğhxıijkqlmnoöprsştuüvwyz"

symbols = [_pad] + list(_punctuation) + list(_extra) + list(_letters)
SPACE_ID = symbols.index(" ")
