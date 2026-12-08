-- Nooj: When Nooj enters the field, your opponent discards 1 card from
-- his/her hand. When Nooj leaves the field, your opponent draws 1 card.
return {
    on_enter = function(ctx)
        ctx:discard_from_hand("opponent", 1)
    end,
    on_leave_field = function(ctx)
        ctx:draw_cards("opponent", 1)
    end,
}
