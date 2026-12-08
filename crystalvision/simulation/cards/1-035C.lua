-- Bard: 《Ice》《Ice》《Dull》: Choose 1 Forward. Dull it.
return {
    activated = {
        cp_cost = { "Ice", "Ice" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:dull() end
        end,
    },
}
