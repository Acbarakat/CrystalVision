-- Zodiark, Keeper of Precepts (3-147L, Summon): If you control a Dark
-- Forward, the cost to cast Zodiark, Keeper of Precepts is reduced by 3.
-- Break all the Forwards opponent controls. You receive damage equal to the
-- number of Forwards broken by this effect.
return {
    cost_reduction = {
        amount = 3,
        condition = { kind = "Forward", scope = "mine", element = "Dark", min = 1 },
    },
    on_play = function(ctx)
        local broken = 0
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            if forward:destroy() then broken = broken + 1 end
        end
        -- Only Forwards actually broken count (Game Research ruling).
        if broken > 0 then ctx:damage_player("mine", broken) end
    end,
}
