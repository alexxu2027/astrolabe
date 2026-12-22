"""Which side of the road each country drives on.

OSV-5M has a `drive_side` column, but it is wrong for some places: it marks
Great Britain, Tanzania, Brunei, Macau, the Falklands, both Virgin Islands and
Christmas Island as driving on the right. This list replaces it. It was checked on
2026-12-21 against Wikidata's "driving side" (P1622), which agrees for every
country in the training photos (it lists Argentina under both sides, for its past).

Codes are ISO 3166-1 alpha-2, territories included, as OSV-5M uses them.
"""

LEFT = frozenset(
    "AG AI AU BB BD BM BN BS BT BW CC CK CX CY DM FJ FK GB GD GG GS GY HK ID IE IM IN JE JM JP KE KI KN KY "
    "LC LK LS MO MS MT MU MV MW MY MZ NA NF NP NR NU NZ PG PK PN SB SC SG SH SR SZ TC TH TK TL TO TT TV TZ UG "
    "VC VG VI WS ZA ZM ZW".split()
)

OSV5M_WRONG = frozenset("BN CX FK GB MO TZ VG VI".split())


def drives_left(country: str) -> bool:
    return country in LEFT
