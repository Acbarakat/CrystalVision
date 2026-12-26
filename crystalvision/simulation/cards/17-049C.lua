-- Cid Pollendina (17-049C): When Cid Pollendina enters the field, you may
-- search for 1 [Category (IV)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", category = "IV" })
        if card then ctx:add_to_hand(card) end
    end,
}
