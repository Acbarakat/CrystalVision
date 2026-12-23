-- Rosso: If Rosso receives damage, reduce the damage by half instead
-- (numbers are rounded up to units of 1000).
return {
    damage_received = { { effect = "halve" } },
}
