-- Thief (3-055C): 《風》《1》《ダル》, put Thief into the Break Zone: Your
-- opponent puts the top 2 cards of his/her deck into the Break Zone.
return {
    activated = {
        cp_cost = { "Wind", "any" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            ctx:mill("opponent", 2)
        end,
    },
}
