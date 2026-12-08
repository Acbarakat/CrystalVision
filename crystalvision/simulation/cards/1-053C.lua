-- Summoner (Ice, 1-053C): 《氷》, put Summoner into the Break Zone:
-- Choose 1 Summon. Cancel its effect.
-- A Summon must be on the stack to choose one.
return {
    activated = {
        cp_cost = { "Ice" },
        discard_source = true,
        condition = function(ctx)
            return ctx:summons_on_stack() > 0
        end,
        on_resolve = function(ctx)
            ctx:cancel_summon()
        end,
    },
}
