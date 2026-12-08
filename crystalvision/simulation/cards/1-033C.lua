-- Argath: When Argath enters the field, your opponent discards 1 card from
-- his/her hand.
return {
    on_enter = function(ctx)
        ctx:discard_from_hand("opponent", 1)
    end,
}
