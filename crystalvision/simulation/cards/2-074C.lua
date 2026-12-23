-- Warrior of Antiquity: For each point of damage you have received, Warrior
-- of Antiquity gains +1000 power. If you have received 6 points of damage,
-- put Warrior of Antiquity into the Break Zone (field ability, no stack).
return {
    power_grants = { { amount = 1000, scale = "damage_received" } },
    break_zone_at_damage = 6,
}
