-- Squall (DFF VIII): If you control Laguna, Squall gains +3000 power. When
-- Squall enters the field, each player discards 1 card from his/her hand. If
-- you control Laguna, your opponent discards 1 more card.
return {
    power_grants = {
        { amount = 3000, scale = "self", control_name = "Laguna" },
    },
    on_enter = function(ctx)
        ctx:discard_card_mandatory()
        ctx:discard_opponent_card()
        if ctx:controls_card_name("Laguna") then
            ctx:discard_opponent_card()
        end
    end,
}
