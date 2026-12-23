-- Kiros: If you control [Card Name (Laguna)], Kiros gains +2000 power and
-- Haste.
return {
    power_grants = { { amount = 2000, scale = "self", control_name = "Laguna" } },
    conditional_keywords = { { keyword = "Haste", control_name = "Laguna" } },
}
