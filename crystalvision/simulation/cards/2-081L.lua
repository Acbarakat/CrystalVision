-- Gabranth: The cost required to play Gabranth onto the field is reduced by 1
-- for each point of damage you have received. If you have received 6 points
-- of damage or more, the Earth Forwards you control gain Brave.
return {
    cost_reduction_per_damage = 1,
    static_grants = { { keyword = "Brave", element = "Earth", kind = "Forward", min_damage = 6 } },
}
