-- Time Mage: 《Ice》《Dull》: Choose 1 Forward. It cannot attack this turn.
return {
    activated = {
        cp_cost = { "Ice" },
        dull_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_forward()
            if target then target:grant_keyword("Cannot Attack") end
        end,
    },
}
