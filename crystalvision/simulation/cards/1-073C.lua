-- Cid Highwind: When the Forward that took damage from Cid Highwind is put
-- from the field into the Break Zone on the same turn, your opponent puts
-- the top 2 cards of his/her deck into the Break Zone.
return {
    on_damaged_forward_break_zone = function(ctx)
        ctx:mill("opponent", 2)
    end,
}
