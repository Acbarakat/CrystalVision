-- Ashe: When Ashe is chosen by a Summon or an ability of your opponent, Ashe
-- gains +3000 power until the end of the turn. 《Water》《Water》: Activate Ashe.
-- Heaven's Wrath 《S》《Water》《Water》: Ashe gains +2000 power and First Strike
-- until the end of the turn.
return {
    on_chosen_by_opponent = function(ctx)
        ctx:source():gain_power(3000)
    end,
    activated = {
        cp_cost = { "Water", "Water" },
        on_resolve = function(ctx)
            ctx:source():activate()
        end,
    },
    activated2 = {
        cp_cost = { "Water", "Water" },
        special_discard = true,
        on_resolve = function(ctx)
            local ashe = ctx:source()
            ashe:gain_power(2000)
            ashe:grant_keyword("First Strike")
        end,
    },
}
