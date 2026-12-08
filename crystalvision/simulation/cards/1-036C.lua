-- Bard: 《Ice》《Dull》, put Bard into the Break Zone: Your opponent discards
-- 1 card from his/her hand.
return {
    activated = {
        cp_cost = { "Ice" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            ctx:discard_from_hand("opponent", 1)
        end,
    },
}
