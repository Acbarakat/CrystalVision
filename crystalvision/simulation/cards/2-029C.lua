-- Imaginary Champion: When Imaginary Champion enters the field, each player
-- discards 1 card from his/her hand.
return {
    on_enter = function(ctx)
        ctx:discard_from_hand("each", 1)
    end,
}
