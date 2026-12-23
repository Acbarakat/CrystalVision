-- Bergan: 《Fire》《1》: Deal all the Forwards opponent controls 1000 damage.
-- When Bergan is chosen by a Summon, put Bergan into the Break Zone.
return {
    activated = {
        cp_cost = { "Fire", "any" },
        on_resolve = function(ctx)
            ctx:deal_damage_opponent_forwards(1000)
        end,
    },
    on_chosen = function(ctx)
        if not ctx:chosen_by_summon() then return end
        local bergan = ctx:source()
        if bergan and bergan:is_on_field() then bergan:put_in_break_zone() end
    end,
}
