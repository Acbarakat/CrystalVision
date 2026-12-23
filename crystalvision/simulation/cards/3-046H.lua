-- White Tiger l'Cie Nimbus (3-046H, EN errata): You can only pay with Ice
-- Backup CP to cast White Tiger l'Cie Nimbus from your hand.
-- You cannot play White Tiger l'Cie Nimbus from your hand due to Summons or
-- abilities.
-- Brave
return {
    cast_cp_from = { element = "Ice" },
    no_effect_play_from_hand = true,
}
