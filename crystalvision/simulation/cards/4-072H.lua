-- Ritz (4-072H): If you control [Card Name (Shara)], Ritz gains +2000 power.
-- BLOCKED (not scripted): Characters you control cannot be returned to their
-- owner's hand by your opponent's Summons or abilities. Returning to hand does
-- not consult field-wide protection (only a card's own printed immunity).
return {
    power_grants = { { amount = 2000, scale = "self", control_name = "Shara" } },
}
