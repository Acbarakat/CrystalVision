-- Zidane (3-056H): When Zidane enters the field, your opponent reveals
-- his/her hand. Select 1 card from their hand. Your opponent discards this
-- card.
-- If your opponent has 2 cards or less in his/her hand, Zidane gains +4000
-- power.
return {
    power_grants = {
        { amount = 4000, scale = "self", condition = { zone = "hand", scope = "opponent", max = 2 } },
    },
    on_enter = function(ctx)
        ctx:reveal_hand_select_discard("opponent")
    end,
}
