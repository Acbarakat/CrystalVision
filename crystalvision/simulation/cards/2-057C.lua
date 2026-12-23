-- Cid Pollendina: 《Dull》: Your opponent shows his/her hand.
return {
    activated = {
        dull_source = true,
        on_resolve = function(ctx)
            ctx:look_at_hand("opponent")
        end,
    },
}
