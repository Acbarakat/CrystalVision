-- Ark Angel EV (4-097H): If Ark Angel EV is dealt damage by a Character,
-- reduce the damage by 2000 instead.
-- BLOCKED (not scripted): If Ark Angel EV deals damage to a Forward, increase
-- the damage by 2000 instead. The engine can double but not add to the damage
-- a particular dealer deals.
local function from(kind)
    return { effect = "reduce", amount = 2000, dealer_type = kind }
end

return {
    damage_received = { from("Forward"), from("Backup"), from("Monster") },
}
