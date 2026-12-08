-- Dark Knight (Earth, 1-092C): For each point of damage you have received,
-- Dark Knight gains +1000 power. Counts the controller's Damage Zone.
return {
    power_grants = { { amount = 1000, scale = "damage_received" } },
}
