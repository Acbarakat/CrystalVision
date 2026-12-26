-- Moogle (XI) (6-058R): Retrieve 《S》《ダル》: Search for 1 card and add it to your
-- hand.
return {
    activated = {
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local card = ctx:search({}, true)
            if card then ctx:add_to_hand(card) end
        end,
    },
}
