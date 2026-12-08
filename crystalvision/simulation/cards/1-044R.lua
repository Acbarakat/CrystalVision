-- Sephiroth: First Strike. When Sephiroth enters the field, each player
-- discards 2 cards from his/her hand.
return {
    keywords = { "First Strike" },
    on_enter = function(ctx)
        ctx:discard_from_hand("each", 2)
    end,
}
