-- Gabranth (Earth, 1-098R): For each point of damage you have received,
-- Gabranth gains +1000 power. If you have received 6 points of damage or
-- more, Gabranth gains Brave.
return {
    -- Printed First Strike/Haste/Brave are only granted by its abilities.
    script_keywords_only = true,
    power_grants = { { amount = 1000, scale = "damage_received" } },
    conditional_keywords = { { keyword = "Brave", min_damage = 6 } },
}
