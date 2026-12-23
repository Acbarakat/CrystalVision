-- Ba'Gamnan: If Ba'Gamnan deals damage to your opponent, the damage becomes 0
-- instead. Opponent must block Ba'Gamnan if possible.
return {
    damage_dealt = { { effect = "zero", to = "player" } },
    must_be_blocked = true,
}
