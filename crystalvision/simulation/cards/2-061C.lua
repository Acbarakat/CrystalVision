-- Ninja: 《Wind》《Wind》: If Ninja deals damage to a Forward this turn, double
-- the damage instead.
return {
    activated = {
        cp_cost = { "Wind", "Wind" },
        on_resolve = function(ctx)
            ctx:source():grant_damage_multiplier(2)
        end,
    },
}
