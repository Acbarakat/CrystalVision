-- Norschtalen (8-058R): When Norschtalen enters the field, you may search for
-- 1 [Category (FFCC)] Backup and add it to your hand.
return {
    on_enter = function(ctx)
        if not ctx:may() then return end
        local card = ctx:search({ kind = "Backup", category = "FFCC" })
        if card then ctx:add_to_hand(card) end
    end,
}
