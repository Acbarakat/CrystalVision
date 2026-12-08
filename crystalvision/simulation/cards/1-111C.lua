-- Tama (WOFF): 《X》《Dull》, put Tama into the Break Zone: Play 1 Character
-- Card of cost X or less from your hand onto the field.
return {
    activated = {
        x_cost = true,
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            ctx:play_from_hand("Character", nil, ctx:x_value())
        end,
    },
}
