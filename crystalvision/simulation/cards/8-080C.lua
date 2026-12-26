-- Luminous Puma (8-080C): When Luminous Puma enters the field, choose 1
-- Forward in your Break Zone. Add it to your hand.
-- Put Luminous Puma into the Break Zone: Choose 1 Forward or Backup in your
-- Break Zone. Add it to your hand.
local CARD = { any_of = { { kind = "Forward" }, { kind = "Backup" } } }
return {
    on_enter = function(ctx) ctx:return_card_from_break_zone({ type = "Forward" }) end,
    activated = {
        discard_source = true,
        condition = function(ctx) return ctx:has_card(CARD) end,
        on_resolve = function(ctx)
            local cards = ctx:select_cards(CARD)
            if cards[1] then ctx:add_to_hand(cards[1]) end
        end,
    },
}
