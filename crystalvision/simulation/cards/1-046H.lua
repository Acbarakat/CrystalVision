-- Terra: The cost required for your opponent to cast Summons increases by 1.
-- Terra cannot be chosen by opponent's Summons.
-- Trance 《S》《Ice》《Ice》: Until the end of the turn, Terra gains +3000
-- power and First Strike.
return {
    summon_cost_increase = { amount = 1, scope = "opponent" },
    unselectable_by = {
        { kind = "summon", opponent = true },
    },
    activated = {
        cp_cost = { "Ice", "Ice" },
        special_discard = true,
        on_resolve = function(ctx)
            local terra = ctx:source()
            if terra then
                terra:gain_power(3000)
                terra:grant_keyword("First Strike")
            end
        end,
    },
}
