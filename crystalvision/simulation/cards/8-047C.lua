-- Waltrill (8-047C): When Waltrill enters the field, place up to 2 cards from
-- your hand at the bottom of your deck in any order. Then, draw the same
-- number of cards as were returned to your deck.
-- 《ダル》, put Waltrill into the Break Zone: Draw 1 card, then place 1 card from
-- your hand at the bottom of your deck. You can only use this ability if you
-- control [Card Name (Norschtalen)].
return {
    on_enter = function(ctx)
        local cards = ctx:select_cards({ zone = "hand", count = 2, up_to = true })
        local returned = ctx:put_cards_on_bottom(cards)
        if returned > 0 then ctx:draw(returned) end
    end,
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:controls_card_name("Norschtalen") end,
        on_resolve = function(ctx)
            ctx:draw(1)
            ctx:hand_to_bottom(1)
        end,
    },
}
