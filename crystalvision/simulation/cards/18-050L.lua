-- Yuffie (18-050L): Haste
-- When Yuffie attacks, activate all the Forwards you control. Until the end of
-- your opponent's turn, Yuffie gains +1000 power and "Yuffie cannot be chosen
-- by your opponent's Summons or abilities."
-- Doom of the Living 《S》《風》《風》《ダル》: Choose any number of Forwards. Divide
-- 24000 damage among them as you like. (Units must be 1000.)
-- BLOCKED (not scripted): the +1000 power lasts to the end of this turn only
-- (needs a duration on target:gain_power)
return {
    keywords = { "Haste" },
    on_attack = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine" })) do
            forward:activate()
        end
        local yuffie = ctx:source()
        yuffie:gain_power(1000)
        yuffie:grant_keyword("Cannot Be Chosen By Opponent", "end_of_opponent_turn")
    end,
    activated = {
        cp_cost = { "Wind", "Wind" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local targets = ctx:choose_targets({ kind = "Forward", count = 24, up_to = true })
            if targets[1] then ctx:divide_damage(targets, 24000, 1000) end
        end,
    },
}
