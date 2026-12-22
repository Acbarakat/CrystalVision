-- Dark Knight (Earth, 2-073C): For each point of damage you have received,
-- Dark Knight gains +1000 power (the controller's Damage Zone size).
return {
    power_grants = { { amount = 1000, scale = "damage_received" } },
}
