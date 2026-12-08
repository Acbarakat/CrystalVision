-- Noel: Haste. If you control [Card Name (Serah)], Noel gains +2000 power.
return {
    keywords = { "Haste" },
    power_grants = { { amount = 2000, scale = "self", control_name = "Serah" } },
}
