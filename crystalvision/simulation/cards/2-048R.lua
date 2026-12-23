-- Rinoa (Backup): When Rinoa enters the field, you may search for 1
-- [Category (VIII)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if ctx:may() then ctx:search_card_type("Forward", "VIII") end
    end,
}
