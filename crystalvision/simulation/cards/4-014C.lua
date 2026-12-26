-- Samurai (4-014C): If you have received 5 points of damage or more, Samurai
-- gains +1000 power and Brave.
return {
    power_grants = { { amount = 1000, scale = "self", condition = { min_damage = 5 } } },
    conditional_keywords = { { keyword = "Brave", min_damage = 5 } },
}
