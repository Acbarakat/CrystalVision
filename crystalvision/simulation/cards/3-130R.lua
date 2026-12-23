-- Cagnazzo (3-130R): If Cagnazzo receives damage during your opponent's
-- turn, reduce the damage by 4000 instead.
-- When Cagnazzo enters the field, until the end of the turn, all the
-- Forwards opponent controls lose 1000 power for every 2 Water Characters
-- you control.
return {
    damage_modifiers = { { amount = -4000, turn = "opponent" } },
    on_enter = function(ctx)
        local pairs_of_water = ctx:count({ scope = "mine", element = "Water" }) // 2
        local targets = ctx:all_matching({ kind = "Forward", scope = "opponent", snapshot = true })
        if pairs_of_water == 0 then return end
        for _, forward in ipairs(targets) do forward:gain_power(-1000 * pairs_of_water) end
    end,
}
