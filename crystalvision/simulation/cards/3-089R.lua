-- The Girl Who Forgot Her Name (3-089R): When The Girl Who Forgot Her Name
-- enters the field, you may search for 1 [Category (WOFF)] Forward and add
-- it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", category = "WOFF" })
        if card then ctx:add_to_hand(card) end
    end,
}
