-- Axis (15-086R): When Axis enters the field, put the top 3 cards of your deck
-- into the Break Zone.
-- Put Axis into the Break Zone: Choose 1 Forward other than [Card Name (Axis)]
-- in your Break Zone. Add it to your hand.
local CARD = { kind = "Forward", exclude_name = "Axis" }
return {
    on_enter = function(ctx) ctx:mill("mine", 3) end,
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_card(CARD) end,
        on_resolve = function(ctx)
            local cards = ctx:select_cards(CARD)
            if cards[1] then ctx:add_to_hand(cards[1]) end
        end,
    },
}
