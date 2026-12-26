-- Cid of Clan Gully (5-103R): When Cid of Clan Gully enters the field, you may
-- search for 1 [Category (FFTA2)] Forward and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Forward", category = "FFTA2" })
        if card then ctx:add_to_hand(card) end
    end,
}
