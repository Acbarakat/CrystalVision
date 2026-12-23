-- White Mage (3-136C): If White Mage or a Forward forming a party with White
-- Mage receives damage, the damage decreases by 3000 instead.
return {
    damage_modifiers = { { amount = -3000, scope = "party" } },
}
